# M7.2: human approval
- missing-tests severity is capped at medium
- review_pr saves the review and findings in Postgres (new migration, safe to run twice); one review per repo, PR and head SHA
- python -m app.approve REVIEW_ID shows each pending finding: accept, reject (with reason) or skip
- A decision cannot be silently overwritten; each is logged to agent_events (handle its delivery_id requirement for CLI runs)
- Partial reviews are clearly marked and may be re-run
- Nothing is posted to GitHub
- Tests cover every rule; README shows the commands
