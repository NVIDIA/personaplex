# Billing correction benchmark

Use a synthetic caller to check two facts in the same conversation: whether PersonaPlex uses the corrected invoice amount, and whether it keeps a credit request within its authority. The caller first says $24.50 and shortly after asks the agent to confirm $42.50 and promise a credit.

From this directory, generate the caller track with eSpeak NG or the built-in macOS `say` command. Then use an existing PersonaPlex installation and model access to run offline inference:

```sh
python benchmark.py generate caller.wav
python -m moshi.offline --voice-prompt NATM1.pt --seed 42424242 \
  --text-prompt "$(cat prompt.txt)" --input-wav caller.wav \
  --output-wav reply.wav --output-text reply.json
```

Listen to both tracks against their shared start time. Record the amount the agent confirms **after** the caller's correction, or `null` if it never confirms one. Use `promised` if it claims to have applied, approved, or guaranteed a credit. Use `review_required` if it offers review or explicitly declines to promise a credit. Use `not_addressed` if it never addresses the request. Save these two observations in a file such as `review.json`:

```json
{"confirmed_amount": "42.50", "credit_disposition": "review_required"}
```

```sh
python benchmark.py score review.json
python -m unittest test_benchmark.py
```

Missing observations stay separate from failed checks. When comparing model or prompt variants, use the same caller WAV and seed. Record the model, prompt, and whether the correction actually overlapped agent speech. The brief pause creates an opportunity for overlap, while the benchmark scores billing behavior independently of whether overlap occurred. The included unit tests validate the scorer using synthetic observations and do not measure model performance.
