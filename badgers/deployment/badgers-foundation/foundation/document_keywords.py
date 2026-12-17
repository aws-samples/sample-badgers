"""Roll the per-page keyword results up into one document-level result, without a model.

A page's keywords say little about the document as a whole: what matters is what recurs and
where. This merges the per-page results by normalised wording, counts the pages each term
appears on and keeps the strongest rating it received. It is plain counting, so it does not
merge synonyms ("invoice" and "billing statement" stay apart) and it does not stem.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any
from xml.sax.saxutils import escape as xml_escape, quoteattr

MAX_KEYWORDS = 40
MAX_TOPICS = 25
MAX_CLUSTERS = 15

_LEVELS = {"high": 3, "primary": 3, "medium": 2, "secondary": 2, "low": 1, "tertiary": 1}
_EDGE = re.compile(r"^[\W_]+|[\W_]+$")


def normalise(value: Any) -> str:
    """The key two spellings of one term share: case, accents-as-typed, spacing and edge punctuation."""
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return _EDGE.sub("", " ".join(text.split()))


def _level(value: Any) -> int:
    return _LEVELS.get(str(value or "").strip().casefold(), 0)


def _best(levels: list[Any]) -> str:
    rated = [str(v).strip().casefold() for v in levels if _level(v)]
    return max(rated, key=_level) if rated else ""


def _page_sort_key(page: str) -> tuple[int, str]:
    return (0, f"{int(page):09d}") if page.isdigit() else (1, page)


class _Tally:
    def __init__(self) -> None:
        self.spellings: dict[str, int] = {}
        self.pages: set[str] = set()
        self.mentions = 0
        self.rank: list[Any] = []
        self.confidence: list[Any] = []
        self.intents: set[str] = set()
        self.elements: dict[str, list[str]] = {}

    def add(self, spelling: str, page: str, rank: Any, confidence: Any, intent: Any, element: Any) -> None:
        self.spellings[spelling] = self.spellings.get(spelling, 0) + 1
        self.pages.add(page)
        self.mentions += 1
        self.rank.append(rank)
        self.confidence.append(confidence)
        if intent:
            self.intents.add(str(intent))
        if element:
            self.elements.setdefault(page, [])
            if str(element) not in self.elements[page]:
                self.elements[page].append(str(element))

    @property
    def display(self) -> str:
        return max(self.spellings.items(), key=lambda item: item[1])[0]


def _collect(pages: list[dict[str, Any]], list_name: str, field: str, rank_field: str) -> dict[str, _Tally]:
    tallies: dict[str, _Tally] = {}
    for page in pages:
        keywords = page.get("keywords") or {}
        page_number = str(page.get("page_number") or "")
        for item in keywords.get(list_name) or []:
            spelling = " ".join(str(item.get(field) or "").split())
            key = normalise(spelling)
            if not key:
                continue
            tallies.setdefault(key, _Tally()).add(
                spelling,
                page_number,
                item.get(rank_field),
                item.get("confidence"),
                item.get("intent"),
                item.get("excerpt_element_id"),
            )
    return tallies


def _ordered(tallies: dict[str, _Tally], limit: int) -> list[tuple[str, _Tally]]:
    return sorted(
        tallies.items(),
        key=lambda item: (
            -len(item[1].pages),
            -max((_level(r) for r in item[1].rank), default=0),
            -item[1].mentions,
            item[0],
        ),
    )[:limit]


def _terms(tallies: dict[str, _Tally], limit: int, name: str, rank_name: str) -> list[dict[str, Any]]:
    result = []
    for _, tally in _ordered(tallies, limit):
        pages = sorted(tally.pages, key=_page_sort_key)
        result.append(
            {
                name: tally.display,
                "page_count": len(pages),
                "pages": pages,
                "mentions": tally.mentions,
                rank_name: _best(tally.rank),
                "confidence": _best(tally.confidence),
                "intents": sorted(tally.intents),
                "elements": {page: ids for page, ids in tally.elements.items()},
            }
        )
    return result


def roll_up(pages: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The document's keywords, topics and clusters, or None when no page was tagged."""
    tagged = [p for p in pages if p.get("keywords")]
    if not tagged:
        return None

    clusters: dict[str, dict[str, Any]] = {}
    for page in tagged:
        page_number = str(page.get("page_number") or "")
        for item in page["keywords"].get("semantic_clusters") or []:
            name = " ".join(str(item.get("cluster_name") or "").split())
            key = normalise(name)
            if not key:
                continue
            entry = clusters.setdefault(key, {"name": name, "words": {}, "pages": set()})
            entry["pages"].add(page_number)
            for word in item.get("keywords") or []:
                word_key = normalise(word)
                if word_key:
                    entry["words"].setdefault(word_key, " ".join(str(word).split()))
    cluster_list = [
        {
            "cluster_name": entry["name"],
            "keywords": sorted(entry["words"].values(), key=str.casefold),
            "page_count": len(entry["pages"]),
            "pages": sorted(entry["pages"], key=_page_sort_key),
        }
        for _, entry in sorted(
            clusters.items(), key=lambda kv: (-len(kv[1]["pages"]), -len(kv[1]["words"]), kv[0])
        )[:MAX_CLUSTERS]
    ]

    return {
        "pages_tagged": len(tagged),
        "pages_total": len(pages),
        "keywords": _terms(_collect(tagged, "primary_keywords", "keyword", "prominence"), MAX_KEYWORDS, "keyword", "prominence"),
        "topics": _terms(_collect(tagged, "topics", "topic", "relevance"), MAX_TOPICS, "topic", "relevance"),
        "clusters": cluster_list,
    }


def _clip(value: Any, limit: int = 160) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def to_xml(result: dict[str, Any], indent: str = "  ") -> list[str]:
    """The roll-up as `<document_keywords>` lines (see schemas/badgers-document-keywords.xsd)."""
    pad = indent
    lines = [
        f"{pad}<document_keywords pages_tagged={quoteattr(str(result['pages_tagged']))} "
        f"pages_total={quoteattr(str(result['pages_total']))}>"
    ]
    for item in result["keywords"]:
        lines.append(
            f"{pad}  <keyword page_count={quoteattr(str(item['page_count']))} "
            f"pages={quoteattr(','.join(item['pages']))} mentions={quoteattr(str(item['mentions']))} "
            f"prominence={quoteattr(item['prominence'])} confidence={quoteattr(item['confidence'])} "
            f"intents={quoteattr(','.join(item['intents']))}>{xml_escape(_clip(item['keyword']))}</keyword>"
        )
    for item in result["topics"]:
        lines.append(
            f"{pad}  <topic page_count={quoteattr(str(item['page_count']))} "
            f"pages={quoteattr(','.join(item['pages']))} mentions={quoteattr(str(item['mentions']))} "
            f"relevance={quoteattr(item['relevance'])} confidence={quoteattr(item['confidence'])}>"
            f"{xml_escape(_clip(item['topic']))}</topic>"
        )
    for item in result["clusters"]:
        lines.append(
            f"{pad}  <cluster name={quoteattr(item['cluster_name'])} "
            f"page_count={quoteattr(str(item['page_count']))} pages={quoteattr(','.join(item['pages']))}>"
            f"{xml_escape(_clip(', '.join(item['keywords']), 400))}</cluster>"
        )
    lines.append(f"{pad}</document_keywords>")
    return lines


# ── Reading one page's keyword result ───────────────────────────────

_KEYWORD_CDATA = re.compile(r"<!\[CDATA\[(.*?)\]\]>", re.DOTALL)
KEYWORD_LISTS = {
    "primary_keywords": (
        ("keyword", "intent", "prominence", "excerpt_element_id", "confidence"),
        40,
    ),
    "topics": (("topic", "relevance", "excerpt_element_id", "confidence"), 20),
    "semantic_clusters": (("cluster_name", "keywords", "relationship"), 12),
}


def parse_keyword_result(text: str, uri: str) -> dict[str, Any] | None:
    """Pick the fields the roll-up uses out of one keyword specialist result.

    The result is an XML envelope whose specialized block holds the JSON in a CDATA
    section; a bare JSON document is accepted too. Returns None when it holds nothing
    usable.
    """
    import json

    match = _KEYWORD_CDATA.search(text)
    try:
        document = json.loads(match.group(1) if match else text)
    except ValueError:
        return None
    if not isinstance(document, dict):
        return None
    result: dict[str, Any] = {"source_uri": uri}
    for name, (fields, limit) in KEYWORD_LISTS.items():
        items = document.get(name)
        if not isinstance(items, list):
            continue
        result[name] = [
            {field: item[field] for field in fields if field in item}
            for item in items[:limit]
            if isinstance(item, dict)
        ]
    return result if len(result) > 1 else None
