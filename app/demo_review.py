from __future__ import annotations

from app.orchestrator import LangGraphWorkflowEngine, WorkflowEngine


def main() -> None:
    engine: WorkflowEngine = LangGraphWorkflowEngine()
    job = {
        "delivery_id": "demo-delivery-001",
        "event": "pull_request",
        "action": "opened",
        "repo": "octocat/hello-world",
        "pr_number": 42,
        "head_sha": "abc123def456",
    }
    changed_files = [
        "README.md",
        "app/webhooks.py",
        "tests/test_webhook.py",
    ]
    result = engine.run(job=job, changed_files=changed_files)

    print(f"Status: {result.status}")
    print(f"Selected reviewers: {', '.join(result.selected_reviewers)}")
    print("Findings:")
    for finding in result.findings:
        print(
            f"  - [{finding.agent}] {finding.severity} ({finding.category}) "
            f"{finding.file}:{finding.line} confidence={finding.confidence:.2f} — {finding.rationale}"
        )
    if result.errors:
        print("Errors:")
        for error in result.errors:
            print(f"  - [{error.agent}] {error.error_type}: {error.message}")


if __name__ == "__main__":
    main()
