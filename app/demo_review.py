from __future__ import annotations

from pathlib import Path

from app.orchestrator import LangGraphWorkflowEngine, ReviewResult, WorkflowEngine

SAMPLE_DIFF_PATH = Path("samples/sample.diff")


def parse_changed_files_from_diff(diff_text: str) -> list[str]:
    files: list[str] = []
    for line in diff_text.splitlines():
        if line.startswith("+++ "):
            target = line[4:].strip()
            if target == "/dev/null":
                continue
            if target.startswith("b/"):
                target = target[2:]
            if target and target not in files:
                files.append(target)
    return files


def run_demo(
    diff_path: Path = SAMPLE_DIFF_PATH,
    engine: WorkflowEngine | None = None,
) -> ReviewResult:
    diff_text = diff_path.read_text(encoding="utf-8")
    changed_files = parse_changed_files_from_diff(diff_text)
    active_engine: WorkflowEngine = engine if engine is not None else LangGraphWorkflowEngine()
    job = {
        "delivery_id": "demo-delivery-001",
        "event": "pull_request",
        "action": "opened",
        "repo": "octocat/hello-world",
        "pr_number": 42,
        "head_sha": "abc123def456",
    }
    return active_engine.run(job=job, changed_files=changed_files, diff=diff_text)


def main() -> None:
    result = run_demo()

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
