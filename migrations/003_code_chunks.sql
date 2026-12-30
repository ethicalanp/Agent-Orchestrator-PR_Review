BEGIN;

CREATE TABLE IF NOT EXISTS code_chunks (
    id BIGSERIAL PRIMARY KEY,
    repo TEXT NOT NULL,
    sha TEXT NOT NULL,
    path TEXT NOT NULL,
    symbol_name TEXT NOT NULL DEFAULT '',
    start_line INTEGER NOT NULL CHECK (start_line >= 1),
    end_line INTEGER NOT NULL CHECK (end_line >= start_line),
    content TEXT NOT NULL,
    search_vector TSVECTOR GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(path, '') || ' ' || coalesce(symbol_name, '') || ' ' || coalesce(content, ''))
    ) STORED,
    UNIQUE (repo, sha, path, start_line, end_line)
);

CREATE INDEX IF NOT EXISTS idx_code_chunks_repo_sha
    ON code_chunks (repo, sha);

CREATE INDEX IF NOT EXISTS idx_code_chunks_search_vector
    ON code_chunks USING GIN (search_vector);

COMMIT;
