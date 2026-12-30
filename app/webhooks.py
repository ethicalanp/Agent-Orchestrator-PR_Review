import hashlib
import hmac
import json
from collections import deque
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from app.config import settings
from app.db import DatabaseUnavailableError, record_webhook_delivery

router = APIRouter()

ALLOWED_PR_ACTIONS = frozenset({"opened", "synchronize", "reopened"})

job_queue: deque[dict[str, Any]] = deque()


def verify_signature(raw_body: bytes, signature: str | None, secret: str) -> bool:
    if not secret or not signature or not signature.startswith("sha256="):
        return False
    digest = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    expected = f"sha256={digest}"
    return hmac.compare_digest(expected.encode("utf-8"), signature.encode("utf-8"))


@router.post("/webhooks/github")
async def github_webhook(request: Request) -> JSONResponse:
    raw_body = await request.body()
    signature = request.headers.get("X-Hub-Signature-256")

    if not verify_signature(raw_body, signature, settings.github_webhook_secret):
        raise HTTPException(status_code=401, detail="Invalid or missing signature")

    event = request.headers.get("X-GitHub-Event", "").strip()
    delivery_id = request.headers.get("X-GitHub-Delivery", "").strip()
    if not event or not delivery_id:
        raise HTTPException(status_code=400, detail="Missing required GitHub headers")

    try:
        payload = json.loads(raw_body)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail="Malformed JSON body") from exc

    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="JSON payload must be an object")

    if event != "pull_request":
        return JSONResponse(status_code=200, content={"status": "ignored"})

    action = payload.get("action")
    if not isinstance(action, str) or not action.strip():
        raise HTTPException(status_code=400, detail="Missing pull_request action")

    if action not in ALLOWED_PR_ACTIONS:
        return JSONResponse(status_code=200, content={"status": "ignored"})

    repository = payload.get("repository")
    repo_full_name = repository.get("full_name") if isinstance(repository, dict) else None
    pull_request = payload.get("pull_request")
    pr_number = pull_request.get("number") if isinstance(pull_request, dict) else None
    head = pull_request.get("head") if isinstance(pull_request, dict) else None
    head_sha = head.get("sha") if isinstance(head, dict) else None

    if (
        not isinstance(repo_full_name, str)
        or not repo_full_name.strip()
        or isinstance(pr_number, bool)
        or not isinstance(pr_number, int)
        or not isinstance(head_sha, str)
        or not head_sha.strip()
    ):
        raise HTTPException(status_code=400, detail="Missing required pull_request fields")

    try:
        is_new = await record_webhook_delivery(
            delivery_id=delivery_id,
            event_type=f"{event}.{action}",
            payload=payload,
            head_sha=head_sha,
        )
    except DatabaseUnavailableError as exc:
        raise HTTPException(status_code=503, detail="Database unavailable") from exc

    if not is_new:
        return JSONResponse(status_code=200, content={"status": "duplicate"})

    job_queue.append(
        {
            "delivery_id": delivery_id,
            "event": event,
            "action": action,
            "repo": repo_full_name,
            "pr_number": pr_number,
            "head_sha": head_sha,
        }
    )
    return JSONResponse(status_code=202, content={"status": "queued"})
