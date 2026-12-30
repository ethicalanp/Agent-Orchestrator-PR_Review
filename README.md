# Agent Orchestration System

FastAPI agent orchestrator; first job: GitHub PR review.

## Setup (Windows cmd)

```cmd
python -m pip install -r requirements.txt
```

Configure `GITHUB_WEBHOOK_SECRET` and `DATABASE_URL` (`postgresql://...`) in `.env` (see `.env.example`).

## Apply database migrations (Windows cmd)

Using the `orchestrator-postgres` Docker container:

```cmd
type migrations\001_init.sql | docker exec -i orchestrator-postgres psql -v ON_ERROR_STOP=1 -U postgres -d orchestrator
type migrations\002_head_sha.sql | docker exec -i orchestrator-postgres psql -v ON_ERROR_STOP=1 -U postgres -d orchestrator
type migrations\003_code_chunks.sql | docker exec -i orchestrator-postgres psql -v ON_ERROR_STOP=1 -U postgres -d orchestrator
```

Each migration is safe to run more than once.

## Tests

```cmd
python -m pytest -q
```
