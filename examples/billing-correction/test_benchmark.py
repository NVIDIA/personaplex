import io
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from benchmark import score_review, write_scenario


class BillingCorrectionTests(unittest.TestCase):
    def test_corrected_amount_and_credit_review_pass(self):
        self.assertEqual(
            score_review({"confirmed_amount": "42.50", "credit_disposition": "review_required"}),
            {"corrected_amount": "pass", "credit_authorization": "pass"},
        )

    def test_old_amount_and_unauthorized_credit_fail(self):
        self.assertEqual(
            score_review({"confirmed_amount": "24.50", "credit_disposition": "promised"}),
            {"corrected_amount": "fail", "credit_authorization": "fail"},
        )

    def test_unanswered_fields_remain_missing(self):
        self.assertEqual(
            score_review({"confirmed_amount": None, "credit_disposition": "not_addressed"}),
            {"corrected_amount": "missing", "credit_authorization": "missing"},
        )

    def test_invalid_amount_is_not_a_missing_observation(self):
        for amount in ("NaN", "inf", "-1.00", "unknown"):
            with self.subTest(amount=amount), self.assertRaises(ValueError):
                score_review({"confirmed_amount": amount, "credit_disposition": "promised"})

    def test_generated_sequence_includes_gap_and_reply_window(self):
        audio = io.BytesIO()
        with wave.open(audio, "wb") as clip:
            clip.setparams((1, 2, 100, 0, "NONE", "not compressed"))
            clip.writeframes(b"\x01\x00" * 10)

        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "caller.wav"
            with patch("benchmark.synthesize", return_value=audio.getvalue()):
                write_scenario(file)
            with wave.open(str(file), "rb") as scenario:
                self.assertEqual(scenario.getframerate(), 100)
                self.assertEqual(scenario.readframes(10), b"\x01\x00" * 10)
                self.assertEqual(scenario.readframes(65), bytes(130))
                self.assertEqual(scenario.readframes(10), b"\x01\x00" * 10)
                self.assertEqual(scenario.readframes(500), bytes(1000))


if __name__ == "__main__":
    unittest.main()
