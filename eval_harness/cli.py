"""CLI entrypoint for the LLM QA evaluation harness."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import click

from .criteria import CriteriaRegistry, load_criteria
from .evaluator import EvalHarness, compare_runs
from .judges import BaseJudge, LocalHeuristicJudge, OpenAICompatibleJudge
from .models import EvalRunResult, TestCase
from .reporters import (
    render_html_dashboard,
    render_markdown_report,
    render_terminal_dashboard,
)


def _load_test_cases(dataset_path: Path) -> List[TestCase]:
    raw_text = dataset_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []
    if dataset_path.suffix.lower() == ".jsonl":
        items = [
            json.loads(line)
            for line in raw_text.splitlines()
            if line.strip()
        ]
    else:
        parsed = json.loads(raw_text)
        items = parsed["cases"] if isinstance(parsed, dict) and "cases" in parsed else parsed
    return [TestCase.model_validate(item) for item in items]


def _build_judge(judge_spec: str) -> BaseJudge:
    if judge_spec == "local":
        return LocalHeuristicJudge()
    if judge_spec.startswith("openai:"):
        model = judge_spec.split(":", 1)[1] or "gpt-4o-mini"
        return OpenAICompatibleJudge(model=model)
    raise click.BadParameter(
        f"Unsupported judge {judge_spec!r}. Use 'local' or 'openai:<model>'."
    )


@click.group()
def cli() -> None:
    """LLM Question-Answering Evaluation Harness."""


@cli.command("run")
@click.option(
    "--dataset",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Path to JSON or JSONL test cases file.",
)
@click.option(
    "--criteria-version",
    default=None,
    help="Semantic version of scoring criteria (defaults to latest).",
)
@click.option(
    "--criteria-dir",
    default=None,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Optional custom directory containing versioned criteria JSON files.",
)
@click.option(
    "--judge",
    default="local",
    show_default=True,
    help="Judge backend: 'local' or 'openai:<model>'.",
)
@click.option("--model-name", default="qa-app", show_default=True)
@click.option("--prompt-version", default="v1", show_default=True)
@click.option(
    "--output-dir",
    default="eval_output",
    show_default=True,
    type=click.Path(path_type=Path),
    help="Directory to write report.json, report.md, and dashboard.html.",
)
def run_cmd(
    dataset: Path,
    criteria_version: Optional[str],
    criteria_dir: Optional[Path],
    judge: str,
    model_name: str,
    prompt_version: str,
    output_dir: Path,
) -> None:
    """Run evaluation on a QA dataset and output dashboard & reports."""
    criteria = load_criteria(version=criteria_version, criteria_dir=criteria_dir)
    judge_impl = _build_judge(judge)
    cases = _load_test_cases(dataset)

    harness = EvalHarness(criteria=criteria, judge=judge_impl)
    result = harness.evaluate(
        cases, model_name=model_name, prompt_version=prompt_version
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(
        result.model_dump_json(indent=2), encoding="utf-8"
    )
    (output_dir / "report.md").write_text(
        render_markdown_report(result), encoding="utf-8"
    )
    (output_dir / "dashboard.html").write_text(
        render_html_dashboard(result), encoding="utf-8"
    )

    click.echo(render_terminal_dashboard(result))
    click.echo("")
    click.echo(
        f"Saved artifacts to {output_dir}/ (report.json, report.md, dashboard.html)"
    )


@cli.command("compare")
@click.argument(
    "baseline_json", type=click.Path(exists=True, path_type=Path)
)
@click.argument(
    "candidate_json", type=click.Path(exists=True, path_type=Path)
)
def compare_cmd(baseline_json: Path, candidate_json: Path) -> None:
    """Compare two evaluation run JSON reports after a model or prompt change."""
    baseline = EvalRunResult.model_validate_json(
        baseline_json.read_text(encoding="utf-8")
    )
    candidate = EvalRunResult.model_validate_json(
        candidate_json.read_text(encoding="utf-8")
    )
    diff = compare_runs(baseline, candidate)
    click.echo(json.dumps(diff, indent=2))


@cli.command("list-criteria")
@click.option(
    "--criteria-dir",
    default=None,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
)
def list_criteria_cmd(criteria_dir: Optional[Path]) -> None:
    """List available versioned scoring criteria."""
    registry = CriteriaRegistry(criteria_dir=criteria_dir)
    for ver in registry.list_versions():
        c = registry.load(ver)
        click.echo(f"v{c.version} [{c.content_hash()}] - {c.description}")


@cli.command("validate-criteria")
@click.option(
    "--criteria-dir",
    default=None,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
)
def validate_criteria_cmd(criteria_dir: Optional[Path]) -> None:
    """Validate all scoring criteria files for schema, weights, and hashes."""
    registry = CriteriaRegistry(criteria_dir=criteria_dir)
    versions = registry.list_versions()
    if not versions:
        raise click.ClickException("No criteria files found.")
    for ver in versions:
        c = registry.load(ver)
        click.echo(f"OK: v{c.version} (hash={c.content_hash()})")


@cli.command("serve")
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8080, show_default=True, type=int)
def serve_cmd(host: str, port: int) -> None:
    """Serve the interactive HTML playground (index.html) locally."""
    import functools
    import http.server
    import socketserver

    root_dir = Path(__file__).resolve().parent.parent
    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler, directory=str(root_dir)
    )
    with socketserver.TCPServer((host, port), handler) as httpd:
        click.echo(f"Serving interactive QA Eval Playground at http://{host}:{port}/index.html")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            click.echo("\nShutting down.")
