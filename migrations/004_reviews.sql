BEGIN;

CREATE TABLE IF NOT EXISTS reviews (
    id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    delivery_id TEXT NOT NULL REFERENCES deliveries(delivery_id),
    repo TEXT NOT NULL,
    pr_number INTEGER NOT NULL CHECK (pr_number >= 1),
    head_sha TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('completed', 'partial')),
    selected_reviewers JSONB NOT NULL DEFAULT '[]'::jsonb,
    errors JSONB NOT NULL DEFAULT '[]'::jsonb,
    dropped_wrong_category INTEGER NOT NULL DEFAULT 0,
    UNIQUE (repo, pr_number, head_sha)
);

CREATE TABLE IF NOT EXISTS review_findings (
    id BIGSERIAL PRIMARY KEY,
    review_id BIGINT NOT NULL REFERENCES reviews(id) ON DELETE CASCADE,
    agent TEXT NOT NULL,
    agents JSONB NOT NULL DEFAULT '[]'::jsonb,
    severity TEXT NOT NULL,
    category TEXT NOT NULL,
    file TEXT NOT NULL,
    line INTEGER NOT NULL CHECK (line >= 1),
    rationale TEXT NOT NULL,
    confidence DOUBLE PRECISION NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    route TEXT NOT NULL CHECK (route IN ('escalate', 'review')),
    route_reason TEXT NOT NULL DEFAULT '',
    decision TEXT NOT NULL DEFAULT 'pending' CHECK (decision IN ('pending', 'accepted', 'rejected', 'skipped')),
    decision_reason TEXT NOT NULL DEFAULT '',
    decided_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_review_findings_review_id
    ON review_findings (review_id);

COMMIT;
