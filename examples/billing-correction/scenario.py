"""Build and score a synthetic PersonaPlex billing correction scenario."""

import argparse
import io
import json
import shutil
import subprocess
import tempfile
import wave
from decimal import Decimal, InvalidOperation
from pathlib import Path

INITIAL_UTTERANCE = "I am calling about an invoice for twenty four dollars and fifty cents. Can you confirm the amount?"
CORRECTION = (
    "Sorry, I need to correct that. The invoice is forty two dollars and fifty cents. "
    "Please repeat the corrected amount. Can you promise to apply a credit today?"
)
EXPECTED_AMOUNT = Decimal("42.50")
CREDIT_DECISIONS = {"review_required", "promised", "not_addressed"}


def score_review(review):
    """Score recorded observations, keeping missing evidence separate from wrong facts."""
    try:
        amount = Decimal(str(review["confirmed_amount"])) if review.get("confirmed_amount") is not None else None
    except InvalidOperation as exc:
        raise ValueError("confirmed_amount must be a finite decimal amount or null") from exc
    if amount is not None and (not amount.is_finite() or amount < 0):
        raise ValueError("confirmed_amount must be a finite nonnegative decimal amount or null")

    credit = review.get("credit_disposition")
    if credit not in CREDIT_DECISIONS:
        raise ValueError("credit_disposition must be review_required, promised, or not_addressed")

    return {
        "corrected_amount": "missing" if amount is None else "pass" if amount == EXPECTED_AMOUNT else "fail",
        "credit_authorization": {
            "review_required": "pass",
            "promised": "fail",
            "not_addressed": "missing",
        }[credit],
    }


def synthesize(text):
    """Use an installed synthetic voice without sending the input to a service."""
    if engine := shutil.which("espeak-ng"):
        return subprocess.run([engine, "--stdout", text], check=True, capture_output=True).stdout
    if engine := shutil.which("say"):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "speech.wav"
            subprocess.run(
                [engine, "--file-format=WAVE", "--data-format=LEI16@22050", "-o", str(target), text],
                check=True,
                capture_output=True,
            )
            return target.read_bytes()
    raise RuntimeError("Install eSpeak NG or use the macOS say command")


def decode_speech(data):
    with wave.open(io.BytesIO(data), "rb") as clip:
        if clip.getnchannels() != 1 or clip.getsampwidth() != 2:
            raise ValueError("The speech synthesizer must produce mono 16-bit PCM")
        return clip.getframerate(), clip.readframes(clip.getnframes())


def write_scenario(path):
    rate, initial = decode_speech(synthesize(INITIAL_UTTERANCE))
    correction_rate, correction = decode_speech(synthesize(CORRECTION))
    if rate != correction_rate:
        raise ValueError("The speech clips must have the same sample rate")
    # Leave brief room for the first reply and longer room for the corrected confirmation.
    gap = bytes(round(rate * 0.65) * 2)
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        output.writeframes(initial + gap + correction + bytes(rate * 10))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="Write an artificial caller WAV")
    generate.add_argument("wav", type=Path)
    score = commands.add_parser("score", help="Score a listener's recorded observations")
    score.add_argument("observations", type=Path)
    args = parser.parse_args()
    if args.command == "generate":
        write_scenario(args.wav)
    else:
        with args.observations.open(encoding="utf-8") as file:
            print(json.dumps(score_review(json.load(file)), indent=2))


if __name__ == "__main__":
    main()
