# M7.1: merge and gate
- Finding category is one of: sql-injection, secrets, input-validation, error-handling, resource-management, missing-tests, documentation, maintainability, other
- Aggregator merges same file + line + category (never "other"): keep all agent names, highest severity and its rationale, lowest confidence
- Each finding gets route "escalate" or "review" with a reason
- escalate: severity high or critical, or confidence below 0.6, or the review is partial
- Everything else: review. No auto-posting
- review_pr prints escalated findings first
- Restrict tests reviewer to category missing-tests and docs reviewer to documentation (prompts + validation); drop wrong-category findings and print the dropped count
- Tests cover every rule
