"""Deterministic, self-contained HTML renderer for BADGERS reports."""

from __future__ import annotations

import html
import json
import re
from typing import Any
from xml.sax.saxutils import escape as xml_escape, quoteattr

from foundation.document_keywords import roll_up, to_xml as keywords_to_xml

import llm_cost


def _e(value: Any) -> str:
    return html.escape(str(value or ""), quote=True)


def _page_card(page: dict[str, Any], index: int) -> str:
    dots = "".join('<i class="dot"></i>' for _ in page["specialists"])
    native_mode = page.get("processing_mode")
    native_page = native_mode in {"native_docx", "native_xlsx", "native_pptx"} or (
        native_mode == "native_pdf" and not (page.get("image_data") or page.get("image_href"))
    )
    native_label = {
        "native_pdf": "Native PDF",
        "native_xlsx": "Native XLSX",
        "native_pptx": "Native PPTX",
    }.get(
        native_mode, "Native DOCX"
    )
    analyzed = int((page.get("workbook_picture_summary") or {}).get("analyzed", 0))
    note = (
        f"{analyzed} picture{'' if analyzed == 1 else 's'} analyzed"
        if native_mode == "native_xlsx" or (native_mode == "native_pptx" and analyzed)
        else "no slide image" if native_mode == "native_pptx"
        else "no Vision image"
    )
    thumbnail = (
        f'<div class="native-thumb">{native_label}<br>{note}</div>'
        if native_page
        else f'<img data-thumb="{index}" alt="Analysis image for page {_e(page["page_number"])}">'
    )
    status = "NATIVE" if native_page else "COMPLETE"
    return f"""<article class="page-card">
<div class="thumb">{thumbnail}</div>
<div class="page-meta"><div><b>Page {_e(page['page_number'])}</b><span class="ok">{status}</span></div>
<p>{_e(page['summary'])}</p><div class="dots">{dots}</div>
<button data-open="{index}">Open page comparison</button></div></article>"""


def _deck_panel_html(report: dict[str, Any]) -> str:
    """The overview's account of a PowerPoint deck as a whole; empty for any other document."""
    deck = report.get("deck_summary")
    if not isinstance(deck, dict) or deck.get("kind") != "pptx":
        return ""
    pictures = deck.get("pictures") or {}
    vision = deck.get("vision") or {}
    hidden = int(deck.get("hidden_slides") or 0)
    rows = [
        ("Slides", f"{deck.get('slides', 0)} in the deck · {deck.get('included_slides', 0)} analyzed"),
        ("Hidden slides", (f"{hidden} hidden · " + ("left out of the analysis" if deck.get("hidden_slides_excluded") else "read")
                           + " (slide numbers are in each page's raw XML)") if hidden else "none"),
        ("Speaker notes", "left out" if deck.get("notes_excluded") else "read"),
        ("Charts read from the file", str(deck.get("charts_read_from_file", 0))),
        ("Pictures", f"{pictures.get('described', 0)} described from their original bytes · {pictures.get('not_analyzed', 0)} not analyzed"),
        ("Vision", f"{vision.get('model_id') or '—'} · {vision.get('calls', 0)} calls ({vision.get('calls_failed', 0)} failed) · "
                   f"{vision.get('input_tokens', 0)} tokens in · {vision.get('output_tokens', 0)} out"),
    ]
    facts = "".join(f"<dt>{_e(label)}</dt><dd>{_e(value)}</dd>" for label, value in rows)
    undescribed = "".join(
        f"<li>{_e(item.get('name'))} (slide{'s' if len(item.get('slides') or []) != 1 else ''} "
        f"{_e(', '.join(str(n) for n in item.get('slides') or []))}) — {_e(item.get('reason') or 'no reason recorded')}</li>"
        for item in pictures.get("not_analyzed_items") or []
    )
    template = "".join(
        f"<li><b>{_e(item.get('source'))}</b> {_e(item.get('text'))}</li>" for item in deck.get("template_text") or []
    )
    return (
        '<article class="card audit-card"><h2>PowerPoint deck</h2>'
        f"<dl>{facts}</dl>"
        + (f"<h3>Pictures not analyzed</h3><ul>{undescribed}</ul>" if undescribed else "")
        + (f"<h3>Text on the masters and layouts (listed once)</h3><ul>{template}</ul>" if template else "")
        + "</article>"
    )


def _tree(page: dict[str, Any]) -> str:
    nodes = []
    for element in page["elements"]:
        tag = _e(element.get("tag") or "P")
        depth = min(int(element.get("depth") or 0), 5)
        nodes.append(
            f'<div class="node" style="margin-left:{depth * 16}px">'
            f'<span class="tag tag-{tag.lower()}">{tag}</span>'
            f'{_e(element.get("text"))}<small>{_e(element.get("id"))}</small></div>'
        )
    return "".join(nodes) or '<p class="muted">No content-tree elements available.</p>'


_HEADING = re.compile(r"^(?:H([1-6])|TITLE)$", re.IGNORECASE)
_MAX_OUTLINE = 60
_MAX_TEXT = 160


def _clip(value: Any, limit: int = _MAX_TEXT) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def build_document_index(report: dict[str, Any]) -> str:
    """The document-wide correlated index: one block per page, as XML text.

    Each page lists its summary, the heading outline of its correlated spine, how many
    elements of each kind it holds, and the keyword/topic result when one exists. The
    page spine itself stays one click away; this is the whole document at a glance.
    """
    out = [
        "<document_spine job_id=%s pages=%s>"
        % (
            quoteattr(str(report.get("job_id") or report.get("report_id") or "")),
            quoteattr(str(len(report["pages"]))),
        )
    ]
    rolled = report.get("document_keywords") or roll_up(report["pages"])
    if rolled:
        out.extend(keywords_to_xml(rolled))
    for page in report["pages"]:
        elements = page.get("elements") or []
        out.append(
            "  <page number=%s source=%s elements=%s specialists=%s>"
            % (
                quoteattr(str(page["page_number"])),
                quoteattr(str(page.get("spine_key") or "")),
                quoteattr(str(len(elements))),
                quoteattr(str(len(page.get("specialists") or []))),
            )
        )
        out.append(f"    <summary>{xml_escape(str(page['summary']))}</summary>")
        headings = [
            element
            for element in elements
            if _HEADING.match(str(element.get("tag") or ""))
        ]
        if headings:
            out.append("    <outline>")
            for element in headings[:_MAX_OUTLINE]:
                out.append(
                    "      <heading tag=%s id=%s>%s</heading>"
                    % (
                        quoteattr(str(element.get("tag") or "")),
                        quoteattr(str(element.get("id") or "")),
                        xml_escape(_clip(element.get("text"))),
                    )
                )
            if len(headings) > _MAX_OUTLINE:
                out.append(f"      <!-- {len(headings) - _MAX_OUTLINE} more headings -->")
            out.append("    </outline>")
        counts: dict[str, int] = {}
        for element in elements:
            tag = str(element.get("tag") or "P")
            counts[tag] = counts.get(tag, 0) + 1
        if counts:
            out.append(
                "    <element_counts>%s</element_counts>"
                % xml_escape(
                    ", ".join(f"{tag}: {n}" for tag, n in sorted(counts.items()))
                )
            )
        keywords = page.get("keywords")
        if keywords:
            out.extend(_keyword_lines(keywords))
        out.append("  </page>")
    out.append("</document_spine>")
    return "\n".join(out)


def _keyword_lines(keywords: dict[str, Any]) -> list[str]:
    lines = ["    <keyword_topics>"]
    for item in keywords.get("primary_keywords") or []:
        lines.append(
            "      <keyword prominence=%s intent=%s element=%s>%s</keyword>"
            % (
                quoteattr(str(item.get("prominence") or "")),
                quoteattr(str(item.get("intent") or "")),
                quoteattr(str(item.get("excerpt_element_id") or "")),
                xml_escape(_clip(item.get("keyword"))),
            )
        )
    for item in keywords.get("topics") or []:
        lines.append(
            "      <topic relevance=%s element=%s>%s</topic>"
            % (
                quoteattr(str(item.get("relevance") or "")),
                quoteattr(str(item.get("excerpt_element_id") or "")),
                xml_escape(_clip(item.get("topic"))),
            )
        )
    for item in keywords.get("semantic_clusters") or []:
        members = ", ".join(str(word) for word in (item.get("keywords") or []))
        lines.append(
            "      <cluster name=%s>%s</cluster>"
            % (quoteattr(str(item.get("cluster_name") or "")), xml_escape(_clip(members)))
        )
    lines.append("    </keyword_topics>")
    return lines


def _secs(value: Any) -> str:
    """A duration in seconds as the reader wants it: 9.6 s, or 2 m 05 s."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return "—"
    if value < 60:
        return f"{value:.1f} s"
    minutes, seconds = divmod(int(round(value)), 60)
    return f"{minutes} m {seconds:02d} s"


def _num(value: Any) -> str:
    return f"{int(value):,}" if isinstance(value, (int, float)) and not isinstance(value, bool) else "—"


_KIND_LABELS = {
    "native": "Python (no model)",
    "model": "Model specialists",
    "assembly": "Report assembly",
    "vision": "Vision (Bedrock)",
    "storage": "Storage",
    "other": "Other",
}


def _tile(label: str, value: str) -> str:
    return f'<div class="stat"><label>{_e(label)}</label><b>{_e(value)}</b></div>'


def _workbook_profile_html(page_number: Any, profile: dict[str, Any]) -> str:
    """One workbook's (or one deck's) split between native extraction and Vision, with the calls and tokens."""
    deck = profile.get("specialist") == "pptx_processor"
    native = profile.get("native") if isinstance(profile.get("native"), dict) else {}
    vision = profile.get("vision") if isinstance(profile.get("vision"), dict) else {}
    totals = vision.get("totals") if isinstance(vision.get("totals"), dict) else {}
    by_kind = profile.get("seconds_by_kind") if isinstance(profile.get("seconds_by_kind"), dict) else {}
    tokens_note = "" if totals.get("tokens_complete", True) else " (a call returned no usage, so this is a floor)"
    tiles = "".join(
        [
            _tile("Total", _secs(profile.get("total_seconds"))),
            _tile("Python", _secs(by_kind.get("native"))),
            _tile("Vision", _secs(by_kind.get("vision"))),
            _tile("Calls", _num(totals.get("calls"))),
            _tile("Tokens in", _num(totals.get("input_tokens"))),
            _tile("Tokens out", _num(totals.get("output_tokens"))),
        ]
    )
    native_rows = "".join(
        f"<dt>{_e(key.replace('_', ' '))}</dt><dd>{_e(_num(value))}</dd>"
        for key, value in native.items()
    )
    phase_rows = "".join(
        f"<tr><td>{_e(phase.get('name'))}</td><td>{_e(_KIND_LABELS.get(str(phase.get('kind')), phase.get('kind')))}</td>"
        f"<td>{_e(_secs(phase.get('seconds')))}</td></tr>"
        for phase in profile.get("phases", [])
        if isinstance(phase, dict)
    )
    call_rows = "".join(
        f"<tr><td>{_e(call.get('object_id'))}</td><td>{_e(call.get('sheet_name'))}</td><td>{_e(call.get('status'))}</td>"
        f"<td>{_e(_secs(call.get('seconds')))}</td><td>{_e(_num(call.get('input_tokens')))}</td>"
        f"<td>{_e(_num(call.get('output_tokens')))}</td></tr>"
        for call in vision.get("calls", [])
        if isinstance(call, dict)
    )
    return (
        f'<article class="card audit-card"><h2>{"PowerPoint processing — whole deck (shown with page " + str(page_number) + ")" if deck else "Workbook processing — page " + str(page_number)}</h2>'
        f'<div class="stats">{tiles}</div>'
        f'<p class="muted">Model {_e(vision.get("model_id") or "—")} · configuration release '
        f'{_e(profile.get("config_release") or "—")} · {_e(totals.get("calls_complete", 0))} of '
        f'{_e(totals.get("calls", 0))} Vision calls completed · longest call {_e(_secs(totals.get("call_seconds_longest")))}'
        f'{_e(tokens_note)}. Total excludes the final writes of the analysis files.</p>'
        f'<h3>Read natively (Python, no model)</h3><dl>{native_rows}</dl>'
        f'<h3>Phases</h3><table class="tbl"><tr><th>Phase</th><th>Kind</th><th>Time</th></tr>{phase_rows}</table>'
        f'<h3>Vision calls</h3><table class="tbl"><tr><th>Picture</th><th>{"Slide" if deck else "Sheet"}</th><th>Status</th>'
        f"<th>Time</th><th>In</th><th>Out</th></tr>{call_rows}</table></article>"
    )


# The agent's own timeline cannot be in the report as built: the agent is still running when the
# report is made. The app puts it here when the report is downloaded.
AGENT_TRACE_MARKER = "<!--BADGERS_AGENT_TRACE-->"


def _tool_scope_html(report: dict[str, Any]) -> str:
    """Render the runtime's availability snapshot, never a claimed usage record."""
    scope = report.get("tool_scope")
    if not isinstance(scope, dict) or scope.get("version") != 1:
        return ""
    effective = [item for item in scope.get("effective_targets", []) if isinstance(item, str)]
    if not effective:
        return ""
    requested = [item for item in scope.get("requested_targets", []) if isinstance(item, str)]
    unavailable = [item for item in scope.get("unavailable_requested_targets", []) if isinstance(item, str)]
    mode = "All deployed tools" if scope.get("requested_mode") == "all" else "Restricted selection"

    def chips(items: list[str]) -> str:
        return "".join(f'<span class="chip">{_e(item)}</span>' for item in items)

    requested_detail = (
        f'<dt>Requested targets</dt><dd><div class="chips">{chips(requested)}</div></dd>'
        if scope.get("requested_mode") == "restricted" and requested
        else ""
    )
    unavailable_detail = (
        f'<dt>Requested but unavailable</dt><dd><div class="chips">{chips(unavailable)}</div></dd>'
        if unavailable
        else ""
    )
    release = _e(scope.get("config_release") or "—")
    return (
        '<article class="card audit-card"><h2>Tool availability</h2>'
        '<p class="muted">This records what the runtime could call for this run, not which tools it used.</p>'
        '<dl>'
        f'<dt>Operator selection</dt><dd>{mode}</dd>'
        f'{requested_detail}'
        f'<dt>Runtime available</dt><dd><div class="chips">{chips(effective)}</div></dd>'
        f'{unavailable_detail}'
        f'<dt>Configuration release</dt><dd>{release}</dd>'
        f'<dt>Audit schema</dt><dd>v{_e(scope.get("version"))}</dd>'
        '</dl></article>'
    )


def _run_profile_html(report: dict[str, Any], prices: Any = None) -> str:
    """The audit view's account of the run: a timeline, time by kind of work, and the workbook split."""
    run = report.get("run_profile") if isinstance(report.get("run_profile"), dict) else {}
    steps = [step for step in run.get("steps", []) if isinstance(step, dict)]
    workbook = [
        (page.get("page_number"), page["processing_profile"])
        for page in report.get("pages", [])
        if isinstance(page.get("processing_profile"), dict) and page["processing_profile"]
    ]
    tool_scope = _tool_scope_html(report)
    if not steps and not workbook:
        return AGENT_TRACE_MARKER + tool_scope + (
            '<article class="card audit-card"><h2>Run profile</h2>'
            '<p class="muted">This report was built before run profiling existed, so it has no timeline.</p></article>'
        )
    wall = run.get("wall_seconds")
    scale = float(wall) if isinstance(wall, (int, float)) and wall > 0 else None
    by_kind = run.get("seconds_by_kind") if isinstance(run.get("seconds_by_kind"), dict) else {}
    tiles = _tile("Active time", _secs(wall)) + (
        _tile("Idle time left out", _secs(run.get("idle_seconds"))) if run.get("idle_seconds") else ""
    ) + "".join(
        _tile(_KIND_LABELS.get(kind, kind), _secs(seconds)) for kind, seconds in by_kind.items()
    ) + _tile("Between steps", _secs(run.get("between_steps_seconds")))
    model = run.get("model_totals") if isinstance(run.get("model_totals"), dict) else {}
    if model.get("calls"):
        floor = " or more" if model.get("tokens_incomplete") else ""
        tiles += (
            _tile("Specialist model calls", _num(model.get("calls")))
            + _tile("Tokens in" + floor, _num(model.get("input_tokens")))
            + _tile("Tokens out" + floor, _num(model.get("output_tokens")))
        )
    step_costs = [llm_cost.step_cost(step.get("usage"), prices) for step in steps]
    specialist_cost = llm_cost.merge(step_costs)
    if steps:
        tiles += _tile("Specialist LLM Cost", llm_cost.format_cost(specialist_cost))
    rows = []
    for step, cost in zip(steps, step_costs):
        offset = step.get("offset_seconds") or 0
        seconds = step.get("seconds") or 0
        left = min(max(offset / scale * 100, 0), 100) if scale else 0
        width = min(max(seconds / scale * 100, 0.8), 100 - left) if scale else 0
        kind = str(step.get("kind") or "other")
        css_kind = kind if kind in _KIND_LABELS else "other"
        usage = step.get("usage") if isinstance(step.get("usage"), dict) else {}
        rows.append(
            f"<tr><td>{_e(step.get('specialist'))}</td><td>{_e(_KIND_LABELS.get(kind, kind))}</td>"
            f"<td>+{_e(_secs(offset))}</td><td>{_e(_secs(seconds))}</td>"
            f"<td>{_e(_num(usage.get('calls')) if usage else '—')}</td>"
            f"<td>{_e(_num(usage.get('input_tokens')) if usage else '—')}</td>"
            f"<td>{_e(_num(usage.get('output_tokens')) if usage else '—')}</td>"
            f'<td title="{_e(llm_cost.cost_note(cost))}">{_e(llm_cost.format_cost(cost))}</td>'
            f'<td class="tlcell"><div class="tl"><i class="{css_kind}" style="left:{left:.2f}%;width:{width:.2f}%"></i></div></td></tr>'
        )
    timeline = (
        '<article class="card audit-card"><h2>Run timeline</h2>'
        f'<div class="stats">{tiles}</div>'
        '<p class="muted">Each step as its own job record shows it; steps can overlap. Kinds are assigned by step name. '
        '"Between steps" is wall time outside every recorded step: the orchestrating agent ran then, and its model calls '
        'and tokens are not itemized here. LLM Cost is an estimate: recorded tokens times list price per million tokens; '
        'a step that calls no model is $0.00, and a "+" means a model had no price or a call returned no usage.</p>'
        '<table class="tbl"><tr><th>Step</th><th>Kind</th><th>Start</th><th>Time</th><th>Calls</th><th>In</th><th>Out</th><th>LLM Cost</th><th></th></tr>'
        f'{"".join(rows)}</table></article>'
        if steps
        else ""
    )
    return AGENT_TRACE_MARKER + tool_scope + timeline + "".join(_workbook_profile_html(number, profile) for number, profile in workbook)


def render_report(report: dict[str, Any], prices: Any = None) -> str:
    """Render a complete offline HTML document from a validated report model.

    ``prices`` are per-million-token model prices for the LLM Cost figures; None shows them as unknown.
    """
    pages = report["pages"]
    raw_execution = report.get("execution_summary")
    execution = raw_execution if isinstance(raw_execution, dict) else None
    if execution is not None:
        try:
            execution = {
                "processor_invocations": int(execution["processor_invocations"]),
                "native_page_evidence_records": int(execution["native_page_evidence_records"]),
                "orchestration_records": int(execution["orchestration_records"]),
                "document_processor_invocations": int(execution["document_processor_invocations"]),
                "pages": execution.get("pages") if isinstance(execution.get("pages"), list) else [],
            }
        except (KeyError, TypeError, ValueError):
            execution = None

    def invocation_label(count: int) -> str:
        return f"{count} processor invocation{'s' if count != 1 else ''}"

    page_execution = {
        str(entry.get("page_number")): entry
        for entry in (execution or {}).get("pages", [])
        if isinstance(entry, dict)
    }

    def page_execution_label(page: dict[str, Any]) -> str:
        entry = page_execution.get(str(page["page_number"]))
        if entry is None:
            return f"{len(page['specialists'])} specialists"
        try:
            processor_count = int(entry.get("processor_invocations", 0))
            native_evidence_count = int(entry.get("native_page_evidence_records", 0))
        except (TypeError, ValueError):
            return f"{len(page['specialists'])} specialists"
        labels = [invocation_label(processor_count)]
        if native_evidence_count:
            labels.append(
                f"{native_evidence_count} native page-evidence record"
                f"{'s' if native_evidence_count != 1 else ''}"
            )
        return " · ".join(labels)

    deck_panel = _deck_panel_html(report)
    cards = "".join(_page_card(page, index) for index, page in enumerate(pages))
    page_costs = [llm_cost.merge([llm_cost.audit_cost(record, prices) for record in page["audit"]]) for page in pages]
    # Each recorded step once, however many pages list it; what no page lists is document-level work.
    seen_records: set[tuple[Any, ...]] = set()
    paged_records = []
    for page in pages:
        for record in page["audit"]:
            key = (record.get("specialist"), record.get("started_at"), record.get("result_s3_key"))
            if key not in seen_records:
                seen_records.add(key)
                paged_records.append(record)
    run_steps = [s for s in (report.get("run_profile") or {}).get("steps", []) if isinstance(s, dict)]
    paged_total = llm_cost.merge([llm_cost.audit_cost(record, prices) for record in paged_records])
    run_total = llm_cost.merge([llm_cost.step_cost(step.get("usage"), prices) for step in run_steps])
    unpaged = None
    if run_steps and paged_total is not None and run_total is not None:
        unpaged = llm_cost.Cost(
            usd=max(run_total.usd - paged_total.usd, 0.0),
            unpriced_models=list(run_total.unpriced_models),
            approximate=run_total.approximate,
            tokens_incomplete=run_total.tokens_incomplete,
        )
    audit_rows = "".join(
        f"""<div class="audit-row"><b>P{_e(page['page_number'])}</b><span>{_e(page_execution_label(page))} · {len(page['elements'])} elements · page spine retained · <span title="{_e(llm_cost.cost_note(cost))}">LLM Cost {_e(llm_cost.format_cost(cost))}</span></span><button data-open="{index}">View →</button></div>"""
        for index, (page, cost) in enumerate(zip(pages, page_costs))
    )
    document_execution = ""
    if execution is not None:
        document_count = execution["document_processor_invocations"]
        document_execution = (
            f"{invocation_label(document_count).replace('processor', 'document-level processor')} · "
        )
    if unpaged is not None:
        audit_rows += (
            '<div class="audit-row"><b>Doc</b><span title="' + _e(llm_cost.cost_note(unpaged)) + '">Not tied to a page '
            "(intake, report build, deck-wide steps) · " + document_execution + "LLM Cost "
            + _e(llm_cost.format_cost(unpaged)) + "</span><span></span></div>"
        )
    document_spine = report.get("document_index") or build_document_index(report)
    run_profile_html = _run_profile_html(report, prices)
    client_pages = [
        {
            "page_number": page["page_number"],
            "summary": page["summary"],
            "processing_mode": page.get("processing_mode", "vision_ai"),
            "image_data": page.get("image_data", ""),
            "image_href": page.get("image_href", ""),
            "enhanced_image_data": page.get("enhanced_image_data", ""),
            "enhanced_image_href": page.get("enhanced_image_href", ""),
            "xml": page["xml"],
            "specialists": page["specialists"],
            "elements": page["elements"],
            "inspections": page.get("inspections", []),
            "workbook_pictures": page.get("workbook_pictures", []),
            "workbook_picture_summary": page.get("workbook_picture_summary", {}),
            # The recorded usage is large; the reader only needs each step's cost as text.
            "audit": [
                {**{k: v for k, v in record.items() if k != "usage"},
                 "cost_text": llm_cost.format_cost(llm_cost.audit_cost(record, prices)),
                 "cost_note": llm_cost.cost_note(llm_cost.audit_cost(record, prices))}
                for record in page["audit"]
            ],
            "page_cost_text": llm_cost.format_cost(page_cost),
            "page_cost_note": llm_cost.cost_note(page_cost),
        }
        for page, page_cost in zip(pages, page_costs)
    ]
    page_json = json.dumps(client_pages, ensure_ascii=False)
    safe_page_json = (
        page_json.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )
    css = r"""
.tlv-scroll{overflow-x:auto;overflow-y:hidden;overscroll-behavior-x:contain;border:1px solid var(--border);border-radius:8px;scrollbar-color:var(--accent) var(--surface2);scrollbar-width:thin}.tlv-scroll::-webkit-scrollbar{height:10px}.tlv-scroll::-webkit-scrollbar-track{background:var(--surface2);border-radius:0 0 7px 7px}.tlv-scroll::-webkit-scrollbar-thumb{background:var(--accent);border:2px solid var(--surface2);border-radius:999px}.tlv-canvas{min-width:900px;padding:6px 8px 4px}.tlv-scroll .tlv-label{position:sticky;left:0;z-index:1;padding-right:8px;background:var(--surface)}.tlv-scroll-hint{margin:6px 0 0;color:var(--muted);font-size:10px}
:root{--bg:#faf9fc;--surface:#fff;--surface2:#f3f1f8;--border:#dedce6;--text:#131920;--muted:#656871;--accent:#4200db;--accent2:#35009e;--soft:#ece8ff;--green:#00802f;--shadow:0 8px 28px #261c4414;--radius:12px;--mono:"SFMono-Regular",Consolas,monospace;--sans:"Amazon Ember","Segoe UI",Arial,sans-serif}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:13px/1.55 var(--sans)}button{font:inherit;cursor:pointer;border:1px solid var(--border);background:#fff;color:var(--text);border-radius:8px;padding:7px 11px}button:hover{border-color:#a995ea;background:var(--soft)}.top{height:66px;background:#17131f;color:#fff;display:flex;align-items:center;padding:0 22px;gap:14px}.logo{width:38px;height:38px;display:grid;place-items:center;border-radius:11px;background:linear-gradient(135deg,#805cff,#4200db);font-size:19px;font-weight:800}.title{flex:1}.title b{display:block}.title span{font-size:10px;color:#c7c1d0}.modes{display:flex;background:#2a2432;padding:3px;border-radius:9px}.modes button{border:0;background:transparent;color:#d3cddc;font-size:11px}.modes button.active{background:#fff;color:#2f1c63}.shell{display:grid;grid-template-columns:68px 1fr;min-height:calc(100vh - 66px)}.rail{background:#efedf4;border-right:1px solid var(--border);padding:12px 7px}.rail button{width:52px;margin-bottom:7px;padding:8px 3px;font-size:10px}.rail button.active{background:var(--soft);color:var(--accent)}main{min-width:0;padding:22px 25px}.view{display:none}.view.active{display:block}.hero{display:grid;grid-template-columns:1.4fr .8fr;gap:14px}.card{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);box-shadow:var(--shadow)}.summary{padding:20px;border-left:3px solid var(--accent)}.summary h1{font-size:20px;margin:5px 0}.summary p,.muted{color:var(--muted)}.chips{display:flex;gap:6px;flex-wrap:wrap;margin-top:12px}.chip{padding:3px 8px;background:var(--surface2);border:1px solid var(--border);border-radius:999px;font-size:10px}.stats{display:grid;grid-template-columns:1fr 1fr;overflow:hidden}.stat{padding:15px;border:1px solid var(--border);margin:-1px}.stat label{display:block;color:var(--muted);font-size:9px;text-transform:uppercase}.stat b{font-size:23px}.section-title{margin:18px 0 9px;font-weight:700}.page-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:12px}.page-card{background:#fff;border:1px solid var(--border);border-radius:10px;overflow:hidden}.thumb{height:150px;background:#d8d6db;padding:12px;text-align:center}.thumb img{height:100%;max-width:100%;object-fit:contain;box-shadow:0 5px 18px #0005}.native-thumb,.native-page-notice{display:grid;place-items:center;min-height:100%;padding:18px;border:1px dashed #8f7ce0;border-radius:8px;background:#f6f3ff;color:#442b9b;font-weight:600}.page-meta{padding:11px}.page-meta>div:first-child{display:flex;justify-content:space-between}.page-meta p{height:39px;overflow:hidden;color:var(--muted);font-size:10px}.page-meta button{width:100%;color:var(--accent);font-size:10px;margin-top:8px}.ok{font-size:8px;color:var(--green)}.dots{display:flex;gap:3px}.dot{width:6px;height:6px;background:var(--accent);border-radius:50%}.reader-nav{display:flex;align-items:center;gap:8px;margin-bottom:10px}.reader-nav strong{flex:1;text-align:center;font-size:18px}.split{display:grid;grid-template-columns:1fr 1fr;gap:12px;height:680px}.pane{display:flex;flex-direction:column;padding:12px;min-height:0}.pane-head{display:flex;align-items:center;margin-bottom:8px}.pane-head span{font-size:10px;color:var(--muted);margin-left:7px}.canvas{flex:1;min-height:0;display:grid;place-items:start center;background:#d2d0d7;border-radius:7px;padding:17px;overflow:auto}.canvas img{max-width:90%;max-height:100%;box-shadow:0 10px 30px #0006}.tabs{display:flex;border-bottom:1px solid var(--border);margin-bottom:10px}.tabs button{border:0;border-radius:0;font-size:10px;color:var(--muted);border-bottom:2px solid transparent}.tabs button.active{color:var(--accent);border-bottom-color:var(--accent)}.tab-panel{display:none;overflow:auto;min-height:0}.tab-panel.active{display:block}.callout{padding:11px;background:var(--soft);border:1px solid #cfc5f5;border-radius:8px;margin-bottom:10px}.tree{font:10px/1.5 var(--mono)}.node{padding:4px 0 4px 9px;border-left:2px solid var(--border)}.node small{color:#9b9da7;margin-left:6px}.tag{display:inline-block;min-width:39px;text-align:center;background:var(--soft);color:var(--accent);border-radius:3px;margin-right:6px;font-size:8px}.code{white-space:pre-wrap;word-break:break-word;background:#191724;color:#eee9f8;border-radius:8px;padding:12px;font:10px/1.5 var(--mono)}.result{border:1px solid var(--border);border-radius:7px;padding:9px;margin-bottom:6px}.result i{float:right;color:var(--green)}.inspection-grid{display:grid;gap:8px}.inspection-card{display:grid;grid-template-columns:140px 1fr;width:100%;padding:0;overflow:hidden;text-align:left;color:var(--text);background:#fff;border:1px solid var(--border);border-radius:8px}.inspection-card:hover:not(:disabled),.inspection-card.selected{border-color:var(--accent);background:var(--soft)}.inspection-card:disabled{cursor:default;opacity:1}.inspection-thumb{min-height:140px;display:grid;place-items:center;padding:8px;background:#d8d6db;color:var(--muted);font-size:9px}.inspection-thumb img{width:100%;max-height:180px;object-fit:contain;box-shadow:0 5px 16px #0004}.inspection-body{min-width:0;padding:9px}.inspection-title{display:flex;justify-content:space-between;gap:7px}.inspection-title b{overflow-wrap:anywhere}.inspection-title em{flex:none;color:var(--green);font-size:8px;font-style:normal}.inspection-body p{margin:6px 0;color:var(--muted);font-size:9px;overflow-wrap:anywhere}.inspection-body p strong{display:block;color:var(--text);font-size:8px;text-transform:uppercase}.inspection-body dl{display:grid;grid-template-columns:48px 1fr;gap:2px 6px;margin:7px 0;font-size:8px}.inspection-body dd{margin:0;overflow-wrap:anywhere}.inspection-note{display:block;color:#8a6500;font-size:8px;margin-top:5px}.image-tabs button[hidden]{display:none}.audit-grid{display:grid;grid-template-columns:1.3fr .7fr;gap:13px}.audit-card{padding:15px;margin-bottom:12px}.audit-row{display:grid;grid-template-columns:35px 1fr auto;align-items:center;gap:8px;padding:9px 0;border-top:1px solid var(--border)}.audit-row:first-of-type{border-top:0}.audit-row span{font-size:10px;color:var(--muted)}dl{display:grid;grid-template-columns:85px 1fr;gap:7px;font-size:10px}dt{color:var(--muted)}dd{margin:0;font-family:var(--mono);word-break:break-all}@media(max-width:850px){.hero,.split,.audit-grid{grid-template-columns:1fr}.inspection-card{grid-template-columns:1fr}.split{height:auto}.pane{min-height:560px}.rail{display:none}.shell{display:block}}@media print{.top,.rail,.reader-nav,.modes{display:none}.shell{display:block}main{padding:0}.view{display:block!important;page-break-after:always}}
.spec-view{margin-left:8px;font-size:12px;padding:2px 10px;border:1px solid var(--border);border-radius:6px;background:var(--surface2);cursor:pointer}
.modal{position:fixed;inset:0;background:#0009;display:flex;align-items:center;justify-content:center;z-index:50;padding:24px}
.modal[hidden]{display:none}
.modal-card{background:var(--surface);border-radius:var(--radius);width:min(1100px,100%);max-height:92vh;display:flex;flex-direction:column;box-shadow:var(--shadow)}
.modal-head{display:flex;gap:8px;align-items:center;padding:12px 16px;border-bottom:1px solid var(--border)}
.modal-head b{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.modal-head button{padding:4px 12px;border:1px solid var(--border);border-radius:6px;background:var(--surface2);cursor:pointer}
.modal-body{margin:0;padding:16px;overflow:auto;font:12.5px/1.55 var(--mono);white-space:pre;color:var(--text);background:var(--surface2)}
.modal-body.wrap{white-space:pre-wrap;word-break:break-word}
.tbl{width:100%;border-collapse:collapse;font-size:10px;margin:6px 0 10px}.tbl th,.tbl td{padding:4px 6px;border-top:1px solid var(--border);text-align:left}.tbl th{color:var(--muted);font-weight:600;border-top:0}.tlcell{width:34%}.tl{position:relative;height:9px;background:var(--surface2);border-radius:5px}.tl i{position:absolute;top:0;height:9px;border-radius:5px;background:var(--accent)}.tl i.native{background:#00802f}.tl i.assembly,.tl i.tool{background:#8a6500}.audit-card h3{font-size:11px;margin:12px 0 4px}.tlv{margin:10px 0 6px;font-size:10px}.tlv-lane{display:grid;grid-template-columns:130px 1fr;align-items:center;gap:8px;padding:2px 0}.tlv-label{color:var(--muted);text-align:right;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.tlv-track{position:relative;height:16px;background:var(--surface2);border-radius:4px}.tlv-track i{position:absolute;top:2px;height:12px;border-radius:3px;background:var(--accent);opacity:.85;min-width:3px}.tlv-track i.native{background:#00802f}.tlv-track i.turn{background:#8a6500}.tlv-track i:hover{opacity:1;outline:1px solid var(--muted)}.tlv-idle{position:absolute;top:-1px;bottom:-1px;border-left:2px dashed var(--muted);opacity:.7}.tlv-phases .tlv-track{height:22px;background:transparent}.tlv-phases i{top:0;height:20px;padding:0 6px;background:var(--soft);border:1px solid #cfc5f5;color:var(--text);font-style:normal;line-height:18px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;opacity:1}.tlv-axis .tlv-track{height:16px;background:transparent}.tlv-axis .tlv-track span{position:absolute;transform:translateX(-50%);color:var(--muted);white-space:nowrap}.tlv-axis .tlv-track span:first-child{transform:none}.tlv-axis .tlv-track span:last-child{transform:translateX(-100%)}
.tk-tag{color:#0b5cad}.tk-attr{color:#8a4b00}.tk-str{color:#0a7a3b}.tk-com{color:#7a7f87;font-style:italic}.tk-cdata{color:#7b3fb3}.tk-key{color:#0b5cad}.tk-num{color:#b3261e}.tk-lit{color:#7b3fb3}
"""
    if execution is not None:
        css += (
            ".stats .stat:nth-child(2) label{font-size:0}"
            ".stats .stat:nth-child(2) label::after{content:'Processor invocations';font-size:9px}"
        )
        report = {
            **report,
            # The fixed report template has one invocation tile. Extend it with
            # escaped, renderer-owned stat markup so legacy reports retain the
            # same layout while new reports distinguish bookkeeping from work.
            "invocation_count": (
                f"{execution['processor_invocations']}</b></div>"
                f'<div class="stat"><label>Native page evidence</label><b>'
                f"{execution['native_page_evidence_records']}</b></div>"
                f'<div class="stat"><label>Orchestration records</label><b>'
                f"{execution['orchestration_records']}"
            ),
        }
    script = r"""
const pages=JSON.parse(document.getElementById('report-data').textContent);
const imageSrc=(data,href,type='image/jpeg')=>data?`data:${type};base64,${data}`:href||'';
document.querySelectorAll('[data-thumb]').forEach(img=>{const p=pages[Number(img.dataset.thumb)],src=imageSrc(p?.image_data,p?.image_href);if(src)img.src=src});
let index=0,selectedInspection=-1,imageMode='page';
const $=s=>document.querySelector(s),$$=s=>[...document.querySelectorAll(s)];
const esc=s=>String(s??'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const dims=v=>Array.isArray(v)&&v.length===2?`${esc(v[0])}×${esc(v[1])} px`:'—';
function show(id){$$('.view').forEach(v=>v.classList.remove('active'));$('#'+id).classList.add('active');$$('[data-view]').forEach(b=>b.classList.toggle('active',b.dataset.view===id))}
function setImageMode(mode){const p=pages[index],inspection=(p.inspections||[])[selectedInspection],image=$('#page-image'),notice=$('#native-page-notice'),native=['native_docx','native_xlsx','native_pptx'].includes(p.processing_mode)||(p.processing_mode==='native_pdf'&&!imageSrc(p.image_data,p.image_href));let src='',alt='',context=p.processing_mode==='native_pdf'?'deterministic PDF preview; Vision was not invoked':'durable report copy';if(native&&mode==='page'){image.hidden=true;notice.hidden=false;notice.textContent=p.processing_mode==='native_xlsx'?pictureNotice(p):p.processing_mode==='native_pptx'?pictureNotice(p):'Native extraction retained this page’s semantic structure. Vision was not invoked.';$('#image-context').textContent=`${({native_pdf:'Native PDF',native_xlsx:'Native XLSX',native_pptx:'Native PPTX'})[p.processing_mode]||'Native DOCX'} extraction — ${p.processing_mode==='native_xlsx'?'pictures analyzed in the workbook step':p.processing_mode==='native_pptx'?((p.workbook_pictures||[]).length?'pictures described from their original bytes in the planning step':'no pictures to describe'):'Vision not invoked'}`;$$('[data-image-mode]').forEach(b=>b.classList.toggle('active',b.dataset.imageMode==='page'));return}notice.hidden=true;image.hidden=false;if(mode==='enhanced'&&imageSrc(p.enhanced_image_data,p.enhanced_image_href)){src=imageSrc(p.enhanced_image_data,p.enhanced_image_href);alt=`Enhanced page ${p.page_number}`}else if(mode==='inspection'&&inspection&&imageSrc(inspection.crop_data,inspection.crop_href,'image/png')){src=imageSrc(inspection.crop_data,inspection.crop_href,'image/png');alt=`Inspected crop ${inspection.region_id||''}`;context=inspection.region_id||'inspection crop'}else{mode='page';src=imageSrc(p.image_data,p.image_href);alt=`Analysis image for page ${p.page_number}`}imageMode=mode;image.src=src;image.alt=alt;$('#image-context').textContent=context;$$('[data-image-mode]').forEach(b=>b.classList.toggle('active',b.dataset.imageMode===mode))}
function inspectionMarkup(p){const inspections=p.inspections||[];if(!inspections.length)return '<p class="muted">No region inspections were recorded for this page.</p>';return inspections.map((r,i)=>{const src=imageSrc(r.crop_data,r.crop_href,'image/png'),image=src?`<img src="${src}" alt="Inspected crop ${esc(r.region_id||i+1)}">`:`<span>${esc(r.error||'Crop unavailable')}</span>`;const reading=r.reading?`<p><strong>Blind reading</strong>${esc(r.reading)}</p>`:'';const concern=r.concern?`<p><strong>Original concern</strong>${esc(r.concern)}</p>`:'';const notes=(Array.isArray(r.notes)?r.notes:[]).map(n=>`<small class="inspection-note">${esc(n)}</small>`).join('');return `<button class="inspection-card" data-inspection="${i}" ${src?'':'disabled'}><div class="inspection-thumb">${image}</div><div class="inspection-body"><div class="inspection-title"><b>${esc(r.region_id||('Region '+(i+1)))}</b><em>${esc(r.confidence||(r.error?'ERROR':'UNRATED'))}${r.capped?' · CAPPED':''}</em></div>${reading}${concern}<dl><dt>Source</dt><dd>${dims(r.source_px_size)}</dd><dt>Output</dt><dd>${dims(r.output_px_size)}</dd><dt>Scale</dt><dd>${r.scale_factor==null?'—':`${esc(r.scale_factor)}×`} · ${esc(r.detail||'—')}</dd><dt>Flagged by</dt><dd>${esc(r.flagged_by||'—')}</dd></dl>${notes}</div></button>`}).join('')}
const hlEsc=s=>String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
function hlJson(src){return hlEsc(src).replace(/("(?:\\.|[^"\\])*")(\s*:)?|\b(?:true|false|null)\b|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/g,(m,s,colon)=>s?`<span class="${colon?'tk-key':'tk-str'}">${s}</span>${colon||''}`:/^[tfn]/.test(m)?`<span class="tk-lit">${m}</span>`:`<span class="tk-num">${m}</span>`)}
function hlCdata(body){const b=body.trim();if(b[0]==='{'||b[0]==='['){try{JSON.parse(b);return hlJson(body)}catch(e){}}return hlEsc(body)}
function hlXml(src){const re=/(<!--[\s\S]*?-->)|(<!\[CDATA\[)([\s\S]*?)(\]\]>)|(<\?[\s\S]*?\?>)|(<\/?)([A-Za-z_][\w:.-]*)((?:\s+[\w:.-]+\s*=\s*(?:"[^"]*"|'[^']*'))*)(\s*\/?>)/g;let out='',last=0,m;while((m=re.exec(src))){out+=hlEsc(src.slice(last,m.index));last=re.lastIndex;if(m[1]||m[5])out+=`<span class="tk-com">${hlEsc(m[1]||m[5])}</span>`;else if(m[2])out+=`<span class="tk-cdata">${hlEsc(m[2])}</span>${hlCdata(m[3])}<span class="tk-cdata">${hlEsc(m[4])}</span>`;else{const attrs=m[8].replace(/([\w:.-]+)(\s*=\s*)("[^"]*"|'[^']*')/g,(a,n,e,v)=>`<span class="tk-attr">${n}</span>${e}<span class="tk-str">${hlEsc(v)}</span>`);out+=`<span class="tk-tag">${hlEsc(m[6])}${m[7]}</span>${attrs}<span class="tk-tag">${hlEsc(m[9])}</span>`}}return out+hlEsc(src.slice(last))}
function hlAuto(text){if(text.length>1500000)return hlEsc(text);const f=text.trim()[0];return f==='{'||f==='['?hlJson(text):hlXml(text)}
let modalText='',modalName='';
function openOutput(i){const s=pages[index].specialists[i];if(!s||!s.output_text)return;modalText=s.output_text;modalName=(s.name||'specialist')+'-page-'+pages[index].page_number+(modalText.trim()[0]==='{'||modalText.trim()[0]==='['?'.json':'.xml');$('#out-title').textContent=(s.name||'specialist')+' · page '+pages[index].page_number;$('#out-meta').textContent=(s.output_bytes||modalText.length)+' bytes · '+(s.s3_uri||'');$('#out-body').innerHTML=hlAuto(modalText);$('#out-modal').hidden=false}
function closeOutput(){$('#out-modal').hidden=true}
function badges(e){const a=e.attrs;if(!a)return'';const b=[];if(a.bbox){const v=a.bbox.split(',').map(Number);if(v.length===4&&v.every(Number.isFinite))b.push(`at ${v[0].toFixed(2)}, ${v[1].toFixed(2)} · ${v[2].toFixed(2)}×${v[3].toFixed(2)}`)}if(a.visible_share&&Number(a.visible_share)<1)b.push(`${Math.round(Number(a.visible_share)*100)}% visible`);if(a.classification)b.push(a.classification+(a.confidence_percent?` ${a.confidence_percent}%`:''));if(a.requires_human_review==='true')b.push('review');if(a.chart_read==='incomplete')b.push('chart not fully read');return b.length?` <span class="muted">${b.map(esc).join(' · ')}</span>`:''}
function pictureLink(p,id){const i=(p.workbook_pictures||[]).findIndex(q=>q.element_id&&q.element_id===id);return i<0?'':` <button class="spec-view" data-pic="${i}">view picture</button>`}
function pictureNotice(p){const s=p.workbook_picture_summary||{},n=(p.workbook_pictures||[]).length,skipped=s.not_analyzed||[];if(p.processing_mode==='native_pptx')return `Native PPTX extraction. ${n} picture${n===1?'':'s'} described from the original image bytes during planning`+(s.hidden?'; this slide is hidden':'')+(skipped.length?`; ${skipped.length} not analyzed (${skipped.map(x=>`${x.object_id}: ${x.reason||x.status}`).join('; ')})`:'')+(s.native_charts?`; ${s.native_charts} chart${s.native_charts===1?'':'s'} read natively`:'')+((s.slide_flags||[]).length?`; flagged: ${s.slide_flags.join(', ')}`:'')+'. '+(n?'Open the Pictures tab to see each picture next to its description.':'No slide image was created.');return `Native XLSX extraction. ${n} embedded picture${n===1?'':'s'} analyzed by the workbook step`+(skipped.length?`; ${skipped.length} not analyzed (${skipped.map(x=>x.object_id).join(', ')})`:'')+(s.native_charts?`; ${s.native_charts} chart${s.native_charts===1?'':'s'} read natively rather than as pictures`:'')+'. Open the Pictures tab to see each picture next to its description.'}
function picturesRender(p){const list=p.workbook_pictures||[],tab=$('[data-tab="pictures"]'),box=$('#pictures'),isPptx=p.processing_mode==='native_pptx',isXlsx=p.processing_mode==='native_xlsx'||isPptx;tab.hidden=!isXlsx;tab.textContent=`Pictures (${list.length})`;if(!isXlsx){box.innerHTML='';return}const s=p.workbook_picture_summary||{};const skipped=(s.not_analyzed||[]).map(x=>`<p class="muted"><strong>Not analyzed</strong>${esc(x.object_id)} (${esc(x.kind)}) — ${esc(x.reason||x.status)}</p>`).join('');const err=s.error?`<p class="muted"><strong>Pictures unavailable</strong>${esc(s.error)}</p>`:'';box.innerHTML=(list.length?list.map((q,i)=>`<button class="inspection-card" data-picture="${i}"><div class="inspection-thumb">${q.image_data?`<img src="data:${esc(q.content_type)};base64,${q.image_data}" alt="Picture ${esc(q.object_id)}">`:'<span>No image shown</span>'}</div><div class="inspection-body"><div class="inspection-title"><b>${esc(q.object_id)}</b><em>${q.status==='not_analyzed'?'NOT DESCRIBED':`${esc(q.confidence_grade)} · ${esc(q.confidence_percent)}%`}</em></div><p><strong>Where</strong>${esc(q.sheet_name)} ${esc(isPptx?(q.position||''):(q.grid_span||''))} · ${esc(q.relation||'')}${q.element_id?` · spine block ${esc(q.element_id)}`:''}${isPptx&&q.visible_share!=null?` · ${Math.round(q.visible_share*100)}% visible`:''}</p>${q.status==='not_analyzed'?`<p><strong>Not described</strong>${esc(q.reason||'no reason recorded')}</p>`:`<p><strong>What it shows</strong>${esc(q.visual_summary)}</p>`}${isPptx?`<p><strong>Author alt text</strong>${q.alt_text?esc(q.alt_text)+(q.alt_text_is_filename?' (a file name)':'')+' — '+esc(q.alt_text_assessment||'not assessed')+(q.alt_text_note?': '+esc(q.alt_text_note):''):'none'}</p>${(q.shared_with_slides||[]).length?`<p><strong>Also on</strong>slide${q.shared_with_slides.length===1?'':'s'} ${esc(q.shared_with_slides.join(', '))} (described once)</p>`:''}${q.image_note?`<p><strong>Image</strong>${esc(q.image_note)}</p>`:''}`:`<p><strong>Relationship to cells</strong>${esc(q.relationship_to_covered_cells)}</p>`}${(q.visible_text||[]).length?`<p><strong>Visible text</strong>${esc(q.visible_text.join(' · '))}</p>`:''}<small class="inspection-note">${esc(q.classification)}${q.requires_human_review?' · needs human review':''}</small></div></button>`).join(''):`<p class="muted">No pictures were analyzed ${isPptx?'on this slide':'for this workbook'}.</p>`)+skipped+err;$$('[data-picture]').forEach(b=>b.onclick=()=>showPicture(Number(b.dataset.picture)))}
function showPicture(i){const p=pages[index],q=(p.workbook_pictures||[])[i];if(!q||!q.image_data)return;const image=$('#page-image');$('#native-page-notice').hidden=true;image.hidden=false;image.src=`data:${q.content_type};base64,${q.image_data}`;image.alt=`Picture ${q.object_id}`;$('#image-context').textContent=`${q.object_id} · ${q.sheet_name} ${q.grid_span||''}`;$$('[data-picture]').forEach(c=>c.classList.toggle('selected',Number(c.dataset.picture)===i))}
function render(){const p=pages[index],native=['native_docx','native_xlsx','native_pptx'].includes(p.processing_mode)||(p.processing_mode==='native_pdf'&&!p.image_data),nativeLabel=({native_pdf:'Native PDF',native_xlsx:'Native XLSX',native_pptx:'Native PPTX'})[p.processing_mode]||'Native DOCX';selectedInspection=-1;$('#counter').textContent=`Page ${p.page_number} of ${pages.length}`;$('#prev').disabled=index===0;$('#next').disabled=index===pages.length-1;$('#page-summary').innerHTML=`<b>Page ${esc(p.page_number)} synthesis</b><br>${esc(p.summary)}`;$('#tree').innerHTML=p.elements.map(e=>`<div class="node" style="margin-left:${Math.min(e.depth||0,5)*16}px"><span class="tag">${esc(e.tag)}</span>${esc(e.text)}<small>${esc(e.id)}</small>${badges(e)}${pictureLink(p,e.id)}</div>`).join('');$('#xml').textContent=p.xml;$('#results').innerHTML=p.specialists.map((s,n)=>{const view=s.output_text?`<button class="spec-view" data-spec="${n}">View XML</button>`:`<small class="muted">${s.output_status&&s.output_status!=='copied'?'output not retained ('+esc(s.output_status)+')':''}</small>`;return `<div class="result"><b>${esc(s.name||s)}</b><i>✓ COMPLETE</i> ${view}<br><small class="muted">${esc(s.s3_uri||'artifact retained')}</small></div>`}).join('');$$('.spec-view[data-spec]').forEach(b=>b.onclick=()=>openOutput(Number(b.dataset.spec)));$$('[data-pic]').forEach(b=>b.onclick=()=>showPicture(Number(b.dataset.pic)));$('#page-audit').innerHTML=((p.audit||[]).length?`<div class="callout" title="${esc(p.page_cost_note||'')}"><b>Page ${esc(p.page_number)} LLM Cost</b>: ${esc(p.page_cost_text||'—')} <small class="muted">estimated from recorded tokens and list prices; steps that call no model are $0.00</small></div>`:'')+(p.audit||[]).map(a=>{const tries=a.attempts||[];const detail=tries.length>1?tries.map((t,n)=>`<br><small class="muted">Attempt ${n+1}: ${esc(t.status)} · ${esc(t.started_at)} → ${esc(t.completed_at)}${t.error?' · '+esc(t.error):''}</small>`).join(''):`<br><small class="muted">${esc(a.started_at)} → ${esc(a.completed_at)}${a.error?' · '+esc(a.error):''}</small>`;return `<div class="result"><b>${esc(a.specialist)}</b><i>${esc(a.status)}${tries.length>1?' after '+tries.length+' attempts':''}</i><br><small class="muted" title="${esc(a.cost_note||'')}">LLM Cost ${esc(a.cost_text||'—')}</small>${detail}</div>`}).join('')||'<p class="muted">No job timing records available.</p>';$('#inspections').innerHTML=inspectionMarkup(p);picturesRender(p);$('[data-tab="inspections"]').textContent=`Inspections (${(p.inspections||[]).length})`;$('[data-image-mode="page"]').textContent=native?nativeLabel:(p.processing_mode==='native_pdf'?'PDF preview':'Page');$('[data-image-mode="enhanced"]').hidden=native||!p.enhanced_image_data;$('[data-image-mode="inspection"]').hidden=true;$$('[data-inspection]').forEach(b=>b.onclick=()=>{selectedInspection=Number(b.dataset.inspection);$$('[data-inspection]').forEach(card=>card.classList.toggle('selected',card===b));$('[data-image-mode="inspection"]').hidden=false;setImageMode('inspection')});setImageMode('page')}
function openPage(i){index=Math.max(0,Math.min(pages.length-1,i));show('reader');render()}
$$('[data-open]').forEach(b=>b.onclick=()=>openPage(+b.dataset.open));
$$('[data-view]').forEach(b=>b.onclick=()=>show(b.dataset.view));
$$('[data-mode]').forEach(b=>b.onclick=()=>{$$('[data-mode]').forEach(x=>x.classList.remove('active'));b.classList.add('active');show(b.dataset.mode==='audit'?'audit':'overview')});
$$('[data-image-mode]').forEach(b=>b.onclick=()=>setImageMode(b.dataset.imageMode));
$('#prev').onclick=()=>openPage(index-1);$('#next').onclick=()=>openPage(index+1);
$$('[data-tab]').forEach(b=>b.onclick=()=>{$$('[data-tab]').forEach(x=>x.classList.remove('active'));$$('.tab-panel').forEach(x=>x.classList.remove('active'));b.classList.add('active');$('#tab-'+b.dataset.tab).classList.add('active')});
document.addEventListener('keydown',e=>{if($('#reader').classList.contains('active')){if(e.key==='ArrowLeft')openPage(index-1);if(e.key==='ArrowRight')openPage(index+1);if(e.key==='Home')show('overview')}});
$('#out-close').onclick=closeOutput;$('#out-modal').onclick=e=>{if(e.target.id==='out-modal')closeOutput()};
$('#out-copy').onclick=()=>{navigator.clipboard&&navigator.clipboard.writeText(modalText)};
$('#out-wrap').onclick=()=>$('#out-body').classList.toggle('wrap');
$('#out-save').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([modalText],{type:'text/plain'}));a.download=modalName;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};
document.addEventListener('keydown',e=>{if(e.key==='Escape')closeOutput()});
render();
"""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{_e(report['title'])} — BADGERS</title><style>{css}</style></head><body>
<header class="top"><div class="logo">B</div><div class="title"><b>BADGERS Analysis Report</b><span>{_e(report['title'])} · {_e(report['created_at'])}</span></div><div class="modes"><button class="active" data-mode="analysis">Analysis</button><button data-mode="audit">Audit Trail</button></div></header><div class="shell"><nav class="rail"><button class="active" data-view="overview">⌂<br>Index</button><button data-view="reader">◫<br>Reader</button><button onclick="print()">⇩<br>Export</button></nav><main>
<section class="view active" id="overview"><div class="hero"><article class="card summary"><span class="muted">DOCUMENT ANALYSIS</span><h1>{_e(report['title'])}</h1><p>{_e(report['summary'])}</p><div class="chips"><span class="chip">{len(pages)} pages</span><span class="chip">{report['specialist_count']} specialists</span><span class="chip">{report['element_count']} elements</span><span class="chip">Page spines retained</span></div></article><article class="card stats"><div class="stat"><label>Pages</label><b>{len(pages)}</b></div><div class="stat"><label>Invocations</label><b>{report['invocation_count']}</b></div><div class="stat"><label>Complete</label><b>{report['complete_count']}</b></div><div class="stat"><label>Failed</label><b>{report['failed_count']}</b></div><div class="stat"><label>Retried</label><b>{report.get('retried_count', 0)}</b></div></article></div>{deck_panel}<h2 class="section-title">Document pages</h2><div class="page-grid">{cards}</div></section>
<section class="view" id="reader"><div class="reader-nav"><button data-view="overview">⌂ Index</button><button id="prev">← Previous</button><strong id="counter"></strong><button id="next">Next →</button></div><div class="split"><article class="card pane"><div class="pane-head"><b>Analysis image</b><span id="image-context">durable report copy</span></div><div class="tabs image-tabs"><button class="active" data-image-mode="page">Page</button><button data-image-mode="enhanced">Enhanced</button><button data-image-mode="inspection" hidden>Inspection</button></div><div class="canvas"><img id="page-image"><div id="native-page-notice" class="native-page-notice" hidden>Native extraction retained this page’s semantic structure. Vision was not invoked.</div></div></article><article class="card pane"><div class="tabs"><button class="active" data-tab="rendered">Rendered Spine</button><button data-tab="inspections">Inspections</button><button data-tab="pictures" hidden>Pictures</button><button data-tab="xml">Raw XML</button><button data-tab="results">Specialists</button><button data-tab="audit">Audit</button></div><div class="tab-panel active" id="tab-rendered"><div class="callout" id="page-summary"></div><div class="tree" id="tree"></div></div><div class="tab-panel" id="tab-inspections"><div class="inspection-grid" id="inspections"></div></div><div class="tab-panel" id="tab-pictures"><div class="inspection-grid" id="pictures"></div></div><div class="tab-panel" id="tab-xml"><pre class="code" id="xml"></pre></div><div class="tab-panel" id="tab-results"><div id="results"></div></div><div class="tab-panel" id="tab-audit"><div id="page-audit"></div></div></article></div></section>
<section class="view" id="audit"><div class="audit-grid"><div>{run_profile_html}<article class="card audit-card"><h2>Per-page breakdown</h2>{audit_rows}</article><article class="card audit-card"><h2>Document-wide correlated index</h2><pre class="code">{_e(document_spine)}</pre></article></div><aside><article class="card audit-card"><h2>Run identity</h2><dl><dt>User</dt><dd>{_e(report['user_name'])}</dd><dt>Session</dt><dd>{_e(report['session_id'])}</dd><dt>Job</dt><dd>{_e(report['report_id'])}</dd><dt>Document</dt><dd>{_e(report['doc_id'])}</dd><dt>Generated</dt><dd>{_e(report['created_at'])}</dd></dl></article></aside></div></section>
</main></div><div class="modal" id="out-modal" hidden><div class="modal-card" role="dialog" aria-modal="true" aria-labelledby="out-title"><div class="modal-head"><b id="out-title"></b><button id="out-wrap">Wrap</button><button id="out-copy">Copy</button><button id="out-save">Download</button><button id="out-close">Close</button></div><small class="muted" id="out-meta" style="padding:6px 16px"></small><pre class="modal-body" id="out-body"></pre></div></div><script id="report-data" type="application/json">{safe_page_json}</script><script>{script}</script></body></html>"""
