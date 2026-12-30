# M4: orchestrator and supervisor
- LangGraph: supervisor -> selected reviewers in parallel -> aggregator
- Input: PR job plus a list of changed file paths
- Supervisor uses rules, no LLM: only .md/.rst files -> docs; any other file -> security, quality, tests; mixed -> all four; empty list -> none
- Reviewers are stubs, no network or LLM calls
- Finding: agent, severity, category, file, line, rationale, confidence (0 to 1)
- One reviewer failing or timing out must not stop the others; report it in the result
- LangGraph stays behind a small WorkflowEngine interface (run, get_state), in-memory checkpoints
- Demo: python -m app.demo_review prints selected reviewers and findings
- Tests cover each line; earlier tests still pass
