# M3: database and event log
- SQL migration in migrations/, safe to run twice
- deliveries table: unique delivery_id (replaces in-memory dedupe)
- agent_events table: id, created_at, delivery_id, event_type, payload jsonb
- agent_events rejects UPDATE, DELETE and TRUNCATE
- Each accepted webhook writes delivery + event in one transaction
- Database down: return 503, record nothing
- Use asyncpg with parameterised queries
- All M2 behaviour still holds; tests cover each line above
- README shows the cmd command to apply the migration