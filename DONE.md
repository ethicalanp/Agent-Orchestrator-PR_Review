# M2: webhook receiver (POST /webhooks/github)
- Verify X-Hub-Signature-256 (HMAC SHA-256, raw body, constant-time compare) before parsing
- Bad or missing signature, or no secret configured: 401
- Signed but malformed JSON or missing fields: 400
- Only pull_request opened/synchronize/reopened is queued: 202
- Other events or actions: 200, ignored
- Repeated X-GitHub-Delivery: 200, not queued again
- In-memory queue and dedupe for now (no Redis yet)
- Tests cover every line above; all tests pass