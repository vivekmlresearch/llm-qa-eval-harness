"""Dashboard table, Markdown, and interactive HTML reporters."""

from __future__ import annotations

import html
from typing import List

from .models import CaseEvaluation, EvalRunResult


def _truncate(text: str, limit: int = 44) -> str:
    clean = " ".join(text.split())
    if len(clean) <= limit:
        return clean
    return clean[: limit - 3] + "..."


def _format_most_common(result: EvalRunResult) -> str:
    s = result.summary
    if not s.most_common_failure_mode:
        return "None (100% pass rate)"
    if len(s.tied_most_common_modes) > 1:
        modes = ", ".join(s.tied_most_common_modes)
        return f"Tie: {modes} ({s.most_common_failure_count} each)"
    pct = (
        (s.most_common_failure_count / s.low_scoring_cases * 100)
        if s.low_scoring_cases
        else 0.0
    )
    return (
        f"{s.most_common_failure_mode} "
        f"({s.most_common_failure_count}/{s.low_scoring_cases} low-scoring, {pct:.0f}%)"
    )


def render_terminal_dashboard(result: EvalRunResult) -> str:
    """Render an ASCII dashboard table and failure mode summary for terminal output."""
    s = result.summary
    lines: List[str] = []
    lines.append("=" * 124)
    lines.append(
        f"LLM QA EVALUATION DASHBOARD | Run: {result.run_id} | "
        f"Model: {result.model_name} | Prompt: {result.prompt_version} | "
        f"Criteria: v{result.criteria_version} ({result.criteria_hash}) | "
        f"Judge: {result.judge_name}"
    )
    lines.append("=" * 124)

    headers = [
        ("ID", 10),
        ("Faith", 6),
        ("Relev", 6),
        ("Compl", 6),
        ("Score", 6),
        ("Status", 6),
        ("Failure Type", 16),
        ("Offending Span", 26),
        ("Passage", 10),
        ("Explanation", 26),
    ]
    header_row = " | ".join(f"{name:<{w}}" for name, w in headers)
    lines.append(header_row)
    lines.append("-" * len(header_row))

    for case in result.cases:
        sc = case.scores
        status = "LOW" if case.is_low_scoring else "PASS"
        if case.failure_explanation:
            fe = case.failure_explanation
            f_type = fe.failure_type.value
            span = _truncate(fe.offending_answer_span or "-", 26)
            passage = _truncate(fe.linked_passage_id or "none", 10)
            expl = _truncate(fe.explanation, 26)
        else:
            f_type = "-"
            span = "-"
            passage = "-"
            expl = "-"

        row_vals = [
            (_truncate(case.test_case_id, 10), 10),
            (f"{sc.faithfulness:.2f}", 6),
            (f"{sc.relevance:.2f}", 6),
            (f"{sc.completeness:.2f}", 6),
            (f"{sc.overall:.2f}", 6),
            (status, 6),
            (_truncate(f_type, 16), 16),
            (span, 26),
            (passage, 10),
            (expl, 26),
        ]
        lines.append(" | ".join(f"{val:<{w}}" for val, w in row_vals))

    lines.append("-" * len(header_row))
    lines.append(
        f"SUMMARY: {s.total_cases} cases | Pass Rate: {s.pass_rate:.1%} | "
        f"Low-Scoring: {s.low_scoring_cases} | "
        f"Avg Faithfulness: {s.avg_faithfulness:.2f} | "
        f"Avg Relevance: {s.avg_relevance:.2f} | "
        f"Avg Completeness: {s.avg_completeness:.2f} | "
        f"Avg Overall: {s.avg_overall:.2f}"
    )
    counts_str = " | ".join(
        f"{mode}: {count}" for mode, count in s.failure_counts.items()
    )
    lines.append(f"FAILURE COUNTS: {counts_str}")
    lines.append(f"MOST COMMON FAILURE MODE: {_format_most_common(result)}")
    lines.append("=" * 124)

    low_cases = [c for c in result.cases if c.is_low_scoring and c.failure_explanation]
    if low_cases:
        lines.append("")
        lines.append("LOW-SCORING CASE DIAGNOSTICS:")
        for c in low_cases:
            fe = c.failure_explanation
            assert fe is not None
            lines.append(
                f"  [{c.test_case_id}] ({fe.failure_type.value}) "
                f"F={c.scores.faithfulness:.2f} R={c.scores.relevance:.2f} C={c.scores.completeness:.2f}"
            )
            lines.append(f"    Question: {c.question}")
            lines.append(f"    Offending Span: \"{fe.offending_answer_span}\"")
            if fe.linked_passage_id:
                title_part = (
                    f" ({fe.linked_passage_title})"
                    if fe.linked_passage_title
                    else ""
                )
                lines.append(
                    f"    Linked Passage: [{fe.linked_passage_id}]{title_part} -> "
                    f"\"{fe.linked_passage_quote or ''}\""
                )
            else:
                lines.append("    Linked Passage: (no passages retrieved)")
            lines.append(f"    Explanation: {fe.explanation}")

    return "\n".join(lines)


def render_markdown_report(result: EvalRunResult) -> str:
    """Render a Markdown evaluation dashboard table and failure summary."""
    s = result.summary
    lines: List[str] = [
        f"# LLM QA Evaluation Report (`{result.run_id}`)",
        "",
        f"- **Model**: `{result.model_name}` | **Prompt**: `{result.prompt_version}`",
        f"- **Criteria**: `v{result.criteria_version}` (`{result.criteria_hash}`) | **Judge**: `{result.judge_name}`",
        f"- **Pass Rate**: {s.pass_rate:.1%} ({s.total_cases - s.low_scoring_cases}/{s.total_cases})",
        f"- **Average Scores**: Faithfulness `{s.avg_faithfulness:.2f}` | Relevance `{s.avg_relevance:.2f}` | Completeness `{s.avg_completeness:.2f}` | Overall `{s.avg_overall:.2f}`",
        f"- **Most Common Failure Mode**: **{_format_most_common(result)}**",
        "",
        "## Failure Mode Breakdown",
        "",
        "| Failure Mode | Count | Share of Low-Scoring |",
        "| --- | ---: | ---: |",
    ]
    for mode, count in s.failure_counts.items():
        share = (count / s.low_scoring_cases * 100) if s.low_scoring_cases else 0.0
        lines.append(f"| `{mode}` | {count} | {share:.0f}% |")

    lines.extend(
        [
            "",
            "## Dashboard Table",
            "",
            "| Case ID | Faithfulness | Relevance | Completeness | Overall | Status | Failure Category | Offending Span | Linked Passage | Explanation |",
            "| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- |",
        ]
    )

    for c in result.cases:
        sc = c.scores
        status = "LOW" if c.is_low_scoring else "PASS"
        if c.failure_explanation:
            fe = c.failure_explanation
            cat = f"`{fe.failure_type.value}`"
            span = f"`{_truncate(fe.offending_answer_span or '-', 50).replace('|', '/')}`"
            passage = f"`{fe.linked_passage_id}`" if fe.linked_passage_id else "none"
            expl = _truncate(fe.explanation, 80).replace("|", "/")
        else:
            cat = "-"
            span = "-"
            passage = "-"
            expl = "-"
        lines.append(
            f"| `{c.test_case_id}` | {sc.faithfulness:.2f} | {sc.relevance:.2f} | "
            f"{sc.completeness:.2f} | {sc.overall:.2f} | {status} | {cat} | "
            f"{span} | {passage} | {expl} |"
        )

    return "\n".join(lines)


def _highlight_span_html(answer: str, span: str) -> str:
    if not span:
        return html.escape(answer)
    idx = answer.find(span)
    if idx == -1:
        return html.escape(answer)
    before = html.escape(answer[:idx])
    match = html.escape(answer[idx : idx + len(span)])
    after = html.escape(answer[idx + len(span) :])
    return f'{before}<mark class="offending-span">{match}</mark>{after}'


def _render_case_row_html(c: CaseEvaluation) -> str:
    sc = c.scores
    fe = c.failure_explanation
    status_badge = (
        '<span class="badge badge-low">LOW</span>'
        if c.is_low_scoring
        else '<span class="badge badge-pass">PASS</span>'
    )
    failure_val = fe.failure_type.value if fe else "none"
    failure_badge = (
        f'<span class="badge badge-{html.escape(failure_val)}">{html.escape(failure_val)}</span>'
        if fe
        else '<span class="muted">-</span>'
    )
    highlighted_answer = _highlight_span_html(
        c.model_answer, fe.offending_answer_span if fe else ""
    )

    if fe:
        passage_link = (
            f'<a href="#passage-{html.escape(c.test_case_id)}-{html.escape(fe.linked_passage_id)}" '
            f'class="passage-link">[{html.escape(fe.linked_passage_id)}]</a> '
            f'<div class="quote-box">"{html.escape(fe.linked_passage_quote or "")}"</div>'
            if fe.linked_passage_id
            else '<span class="muted">No passage</span>'
        )
        expl_html = html.escape(fe.explanation)
        span_html = (
            f'<code class="span-quote">"{html.escape(fe.offending_answer_span)}"</code>'
            if fe.offending_answer_span
            else '<span class="muted">(empty)</span>'
        )
    else:
        passage_link = '<span class="muted">-</span>'
        expl_html = '<span class="muted">Passed all thresholds</span>'
        span_html = '<span class="muted">-</span>'

    passages_html = "".join(
        f'<div id="passage-{html.escape(c.test_case_id)}-{html.escape(p.id)}" '
        f'class="passage-card {"linked" if fe and fe.linked_passage_id == p.id else ""}">'
        f'<strong>[{html.escape(p.id)}] {html.escape(p.title)}</strong>'
        f'<p>{html.escape(p.text)}</p></div>'
        for p in c.retrieved_passages
    ) or '<p class="muted">No retrieved passages.</p>'

    return f"""
    <tr class="case-row" data-status="{"low" if c.is_low_scoring else "pass"}" data-failure="{html.escape(failure_val)}">
      <td><code>{html.escape(c.test_case_id)}</code><br>{status_badge}</td>
      <td>
        <div class="q-text">{html.escape(c.question)}</div>
        <details class="case-details">
          <summary>Inspect answer, reference &amp; passages</summary>
          <div class="detail-grid">
            <div><strong>Model Answer:</strong><p>{highlighted_answer}</p></div>
            <div><strong>Reference Answer:</strong><p>{html.escape(c.reference_answer)}</p></div>
          </div>
          <div class="passages-list"><strong>Retrieved Passages:</strong>{passages_html}</div>
        </details>
      </td>
      <td class="num">{sc.faithfulness:.2f}</td>
      <td class="num">{sc.relevance:.2f}</td>
      <td class="num">{sc.completeness:.2f}</td>
      <td class="num"><strong>{sc.overall:.2f}</strong></td>
      <td>{failure_badge}</td>
      <td>{span_html}</td>
      <td>{passage_link}</td>
      <td>{expl_html}</td>
    </tr>
    """


def render_html_dashboard(result: EvalRunResult) -> str:
    """Render a self-contained interactive HTML evaluation dashboard."""
    s = result.summary
    rows_html = "\n".join(_render_case_row_html(c) for c in result.cases)

    max_fail = max(s.failure_counts.values()) if s.failure_counts else 0
    bars_html = ""
    for mode, count in s.failure_counts.items():
        width_pct = (count / max_fail * 100) if max_fail > 0 else 0
        bars_html += f"""
        <div class="bar-row">
          <span class="bar-label">{html.escape(mode)}</span>
          <div class="bar-track"><div class="bar-fill bar-{html.escape(mode)}" style="width:{width_pct:.0f}%"></div></div>
          <span class="bar-val">{count}</span>
        </div>
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>LLM QA Evaluation Dashboard - {html.escape(result.run_id)}</title>
<style>
  :root {{
    --bg: #0f172a; --card: #1e293b; --border: #334155; --text: #f1f5f9;
    --muted: #94a3b8; --accent: #38bdf8; --pass: #22c55e; --low: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); padding: 24px; }}
  .container {{ max-width: 1400px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px; font-size: 24px; }}
  .meta {{ color: var(--muted); font-size: 13px; margin-bottom: 20px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 14px; margin-bottom: 20px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .kpi-label {{ color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }}
  .kpi-value {{ font-size: 22px; font-weight: 700; margin-top: 6px; }}
  .panel {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 20px; }}
  .bar-row {{ display: flex; align-items: center; gap: 12px; margin: 8px 0; }}
  .bar-label {{ width: 140px; font-size: 13px; font-family: monospace; }}
  .bar-track {{ flex: 1; height: 12px; background: #0f172a; border-radius: 999px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 999px; }}
  .bar-hallucination {{ background: #ef4444; }}
  .bar-missing_context {{ background: #f59e0b; }}
  .bar-wrong_retrieval {{ background: #a855f7; }}
  .bar-refusal {{ background: #38bdf8; }}
  .bar-val {{ width: 32px; text-align: right; font-weight: 600; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 14px; }}
  .filter-btn {{ background: var(--card); color: var(--text); border: 1px solid var(--border); padding: 6px 12px; border-radius: 8px; cursor: pointer; font-size: 13px; }}
  .filter-btn.active {{ border-color: var(--accent); color: var(--accent); }}
  .search-box {{ margin-left: auto; background: #0f172a; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 6px 12px; min-width: 240px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 10px; border-bottom: 1px solid var(--border); vertical-align: top; }}
  th {{ color: var(--muted); font-weight: 600; background: #162032; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; margin-top: 4px; }}
  .badge-pass {{ background: rgba(34,197,94,.18); color: #4ade80; }}
  .badge-low {{ background: rgba(239,68,68,.18); color: #f87171; }}
  .badge-hallucination {{ background: rgba(239,68,68,.18); color: #fca5a5; }}
  .badge-missing_context {{ background: rgba(245,158,11,.18); color: #fcd34d; }}
  .badge-wrong_retrieval {{ background: rgba(168,85,247,.18); color: #d8b4fe; }}
  .badge-refusal {{ background: rgba(56,189,248,.18); color: #7dd3fc; }}
  .offending-span {{ background: rgba(239,68,68,.35); color: #fff; padding: 1px 4px; border-radius: 4px; }}
  .span-quote {{ display: block; color: #fca5a5; font-size: 12px; white-space: pre-wrap; }}
  .quote-box {{ color: var(--muted); font-size: 12px; margin-top: 4px; font-style: italic; }}
  .passage-link {{ color: var(--accent); text-decoration: none; font-family: monospace; }}
  .muted {{ color: var(--muted); }}
  details.case-details {{ margin-top: 6px; }}
  details.case-details summary {{ cursor: pointer; color: var(--accent); font-size: 12px; }}
  .detail-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 8px; background: #0f172a; padding: 10px; border-radius: 8px; }}
  .passage-card {{ background: #0f172a; border: 1px solid var(--border); border-radius: 6px; padding: 8px; margin-top: 6px; }}
  .passage-card.linked {{ border-color: var(--accent); }}
</style>
</head>
<body>
<div class="container">
  <h1>LLM QA Evaluation Dashboard</h1>
  <div class="meta">
    Run <code>{html.escape(result.run_id)}</code> &middot; Model <code>{html.escape(result.model_name)}</code> &middot;
    Prompt <code>{html.escape(result.prompt_version)}</code> &middot; Criteria <code>v{html.escape(result.criteria_version)}</code>
    (<code>{html.escape(result.criteria_hash)}</code>) &middot; Judge <code>{html.escape(result.judge_name)}</code>
  </div>

  <div class="kpi-grid">
    <div class="kpi"><div class="kpi-label">Pass Rate</div><div class="kpi-value">{s.pass_rate:.1%}</div></div>
    <div class="kpi"><div class="kpi-label">Avg Faithfulness</div><div class="kpi-value">{s.avg_faithfulness:.2f}</div></div>
    <div class="kpi"><div class="kpi-label">Avg Relevance</div><div class="kpi-value">{s.avg_relevance:.2f}</div></div>
    <div class="kpi"><div class="kpi-label">Avg Completeness</div><div class="kpi-value">{s.avg_completeness:.2f}</div></div>
    <div class="kpi"><div class="kpi-label">Most Common Failure</div><div class="kpi-value" style="font-size:16px">{html.escape(_format_most_common(result))}</div></div>
  </div>

  <div class="panel">
    <strong>Failure Mode Distribution</strong>
    {bars_html}
  </div>

  <div class="panel">
    <div class="controls">
      <button class="filter-btn active" onclick="filterRows('all', this)">All ({s.total_cases})</button>
      <button class="filter-btn" onclick="filterRows('low', this)">Low-Scoring ({s.low_scoring_cases})</button>
      <button class="filter-btn" onclick="filterRows('hallucination', this)">Hallucination ({s.failure_counts.get('hallucination', 0)})</button>
      <button class="filter-btn" onclick="filterRows('missing_context', this)">Missing Context ({s.failure_counts.get('missing_context', 0)})</button>
      <button class="filter-btn" onclick="filterRows('wrong_retrieval', this)">Wrong Retrieval ({s.failure_counts.get('wrong_retrieval', 0)})</button>
      <button class="filter-btn" onclick="filterRows('refusal', this)">Refusal ({s.failure_counts.get('refusal', 0)})</button>
      <input class="search-box" type="search" placeholder="Search question, span, or ID..." oninput="searchRows(this.value)" />
    </div>
    <table>
      <thead>
        <tr>
          <th>Case</th>
          <th>Question &amp; Details</th>
          <th class="num">Faith</th>
          <th class="num">Relev</th>
          <th class="num">Compl</th>
          <th class="num">Overall</th>
          <th>Failure Mode</th>
          <th>Offending Span</th>
          <th>Linked Passage</th>
          <th>Explanation</th>
        </tr>
      </thead>
      <tbody id="cases-body">
        {rows_html}
      </tbody>
    </table>
  </div>
</div>
<script>
  let activeFilter = 'all';
  let searchQuery = '';
  function applyFilters() {{
    const rows = document.querySelectorAll('#cases-body tr.case-row');
    rows.forEach(row => {{
      const status = row.dataset.status;
      const failure = row.dataset.failure;
      const matchesFilter =
        activeFilter === 'all' ||
        (activeFilter === 'low' && status === 'low') ||
        failure === activeFilter;
      const matchesSearch = !searchQuery || row.textContent.toLowerCase().includes(searchQuery);
      row.style.display = (matchesFilter && matchesSearch) ? '' : 'none';
    }});
  }}
  function filterRows(mode, btn) {{
    activeFilter = mode;
    document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    applyFilters();
  }}
  function searchRows(q) {{
    searchQuery = q.trim().toLowerCase();
    applyFilters();
  }}
</script>
</body>
</html>
"""
