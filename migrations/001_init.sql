BEGIN;

CREATE TABLE IF NOT EXISTS deliveries (
    id BIGSERIAL PRIMARY KEY,
    delivery_id TEXT NOT NULL UNIQUE,
    received_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS agent_events (
    id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    delivery_id TEXT NOT NULL REFERENCES deliveries(delivery_id),
    event_type TEXT NOT NULL,
    payload JSONB NOT NULL
);

CREATE OR REPLACE FUNCTION prevent_agent_events_mutation()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
    RAISE EXCEPTION 'agent_events is append-only; % is not allowed', TG_OP;
END;
$$;

DROP TRIGGER IF EXISTS agent_events_no_update_delete ON agent_events;
CREATE TRIGGER agent_events_no_update_delete
    BEFORE UPDATE OR DELETE ON agent_events
    FOR EACH STATEMENT
    EXECUTE FUNCTION prevent_agent_events_mutation();

DROP TRIGGER IF EXISTS agent_events_no_truncate ON agent_events;
CREATE TRIGGER agent_events_no_truncate
    BEFORE TRUNCATE ON agent_events
    FOR EACH STATEMENT
    EXECUTE FUNCTION prevent_agent_events_mutation();

COMMIT;
