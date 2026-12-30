# M6.2: keyword retrieval
- Index the repo's .py files at the PR base SHA via app/github.py, in chunks by function/class
- Store in Postgres code_chunks (new migration migrations/003_code_chunks.sql, safe to run twice) with repo, sha, path, lines; search with full-text search
- Query from names in the diff; return at most 5 chunks within a size limit, filtered by repo and sha
- Reviewers get them as untrusted context; findings still only for changed files
- Retrieval failure: review continues
- review_pr always prints one of: chunks used (path and lines), "no related code found", or "context unavailable: <reason>"
- Tests use no network and cover all three messages; README shows the migration command
