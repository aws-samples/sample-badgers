"""Carry every specialist's own output into the page spine, by code rather than by the model.

The correlation specialist is a model rewriting several specialists' results into one tree.
It can shorten or drop what it does not understand, and the spine's enrichments name only
chart, table and diagram. So after the model has answered, the correlator's code adds a
`<specialist_outputs>` block to the spine holding each result's `<specialized>` section
verbatim. Nothing then depends on the model having copied it, and the spine stays
self-contained when no report is ever built.

Each entry says what happened to it (`status`):

  attached    the specialized section was copied as is
  raw         the result has no specialized section (a specialist outside the common
              envelope); the whole result is kept as text
  unparsed    a specialized section was found but is not well-formed XML; kept as text
  omitted     larger than MAX_OUTPUT_BYTES; only the S3 URI is recorded
  unreadable  the result could not be read

The shape is badgers-content-tree.xsd (SpecialistOutputsType) and the envelope each
specialist uses is badgers-specialist-outputs.xsd.
"""

from __future__ import annotations

import re
from typing import Any
from xml.sax.saxutils import quoteattr

MAX_OUTPUT_BYTES = 262144

_SPECIALIZED = re.compile(r"<specialized\b[^>]*>.*</specialized>", re.DOTALL)
_SPECIALIZED_TYPE = re.compile(r"<specialized\b[^>]*?\btype\s*=\s*[\"']([^\"']*)[\"']")
_CONFIDENCE = re.compile(r"<metadata\b.*?<confidence>\s*([^<]*?)\s*</confidence>", re.DOTALL)
_EXISTING = re.compile(r"[ \t]*<specialist_outputs\b.*?</specialist_outputs>[ \t]*\n?", re.DOTALL)
_TOKEN = re.compile(
    r"<!--.*?-->|<!\[CDATA\[.*?\]\]>|<\?.*?\?>|<(/?)([A-Za-z_][\w:.-]*)[^<>]*?(/?)>",
    re.DOTALL,
)


def _cdata(text: str) -> str:
    return "<![CDATA[" + text.replace("]]>", "]]]]><![CDATA[>") + "]]>"


def _well_formed(snippet: str) -> bool:
    try:
        from defusedxml.ElementTree import fromstring

        fromstring(snippet.encode("utf-8"))
        return True
    except Exception:  # noqa: BLE001 - any parse failure means "keep it as text"
        return False


def build_entry(name: str, uri: str, content: str | None) -> str:
    """One `<specialist_output>` element for a specialist's saved result."""
    head = f"name={quoteattr(name)} s3_uri={quoteattr(uri)}"
    if content is None:
        return f"    <specialist_output {head} status=\"unreadable\"/>"
    size = len(content.encode("utf-8"))
    if size > MAX_OUTPUT_BYTES:
        return (
            f"    <specialist_output {head} status=\"omitted\" bytes=\"{size}\" "
            f"reason={quoteattr(f'larger than {MAX_OUTPUT_BYTES} bytes; read it at s3_uri')}/>"
        )
    match = _SPECIALIZED.search(content)
    if not match:
        return (
            f"    <specialist_output {head} status=\"raw\" bytes=\"{size}\">"
            f"{_cdata(content.strip())}</specialist_output>"
        )
    snippet = match.group(0)
    type_match = _SPECIALIZED_TYPE.search(snippet)
    confidence = _CONFIDENCE.search(content)
    extra = f" type={quoteattr(type_match.group(1))}" if type_match else ""
    if confidence and confidence.group(1):
        extra += f" confidence={quoteattr(confidence.group(1))}"
    if _well_formed(snippet):
        return (
            f"    <specialist_output {head}{extra} status=\"attached\" bytes=\"{size}\">\n"
            f"{snippet}\n    </specialist_output>"
        )
    return (
        f"    <specialist_output {head}{extra} status=\"unparsed\" bytes=\"{size}\">"
        f"{_cdata(snippet)}</specialist_output>"
    )


def build_block(results: list[dict[str, Any]]) -> str:
    """`<specialist_outputs>` for results shaped {name, uri, content (None if unreadable)}."""
    entries = [build_entry(r["name"], r["uri"], r.get("content")) for r in results]
    return (
        f"  <specialist_outputs count=\"{len(entries)}\">\n"
        + "\n".join(entries)
        + "\n  </specialist_outputs>\n"
    )


def _insertion_point(spine: str) -> int:
    """Where a top-level `<specialist_outputs>` goes: before `review`, `summary` or the root's end."""
    depth = 0
    root_end = -1
    for token in _TOKEN.finditer(spine):
        name = token.group(2)
        if name is None:
            continue
        closing, selfclosing = bool(token.group(1)), bool(token.group(3))
        if closing:
            depth -= 1
            if depth == 0:
                root_end = token.start()
            continue
        if depth == 1 and name in {"review", "summary"}:
            return token.start()
        if not selfclosing:
            depth += 1
    if root_end >= 0:
        return root_end
    return spine.rfind("</unified_document>")


def attach(spine: str, results: list[dict[str, Any]]) -> str:
    """The spine with a `<specialist_outputs>` block added, replacing any the model wrote."""
    if not results:
        return spine
    spine = _EXISTING.sub("", spine)
    at = _insertion_point(spine)
    if at < 0:
        return spine
    line_start = spine.rfind("\n", 0, at) + 1
    if not spine[line_start:at].strip():
        at = line_start
    return spine[:at] + build_block(results) + spine[at:]


def attached_entries(spine: str) -> list[dict[str, str]]:
    """The name, URI, type and status of every entry in a spine's `<specialist_outputs>`."""
    entries = []
    for match in re.finditer(r"<specialist_output\b([^>]*?)/?>", spine):
        attrs = dict(re.findall(r"([\w:-]+)\s*=\s*\"([^\"]*)\"", match.group(1)))
        if "name" in attrs:
            entries.append(attrs)
    return entries
