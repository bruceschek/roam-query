"""Interactive query tool for a Roam Research graph backup.

Loads the exported .json graph, then repeatedly prompts for a page title.
For each query it finds the page whose title matches (case-insensitive),
reconstructs the page as plain indented text, prints it, and writes it to
the output/ folder. If no exact title match exists it falls back to fuzzy
matching and clearly flags that the result is a guess.
"""

from __future__ import annotations

import difflib
import json
import re
import sys
from pathlib import Path

# --- Paths -------------------------------------------------------------------

ROOT = Path(__file__).parent
INPUT_DIR = ROOT / "input"
OUTPUT_DIR = ROOT / "output"

# Roam exports indent nested blocks; we mirror that with this many spaces.
INDENT = "  "


# --- Graph model -------------------------------------------------------------


class Graph:
    """Holds the parsed graph plus lookup indexes built once at load time."""

    def __init__(self, pages: list[dict]):
        self.pages = pages
        # Lowercased title -> page node, for case-insensitive exact lookup.
        self.by_title: dict[str, dict] = {}
        # Block uid -> node, for resolving ((uid)) block references.
        self.by_uid: dict[str, dict] = {}
        # Referenced uid -> set of page titles that reference it (backlinks).
        self.backlinks: dict[str, set[str]] = {}
        self._index(pages)
        self._build_backlinks(pages)

    def _index(self, nodes: list[dict]) -> None:
        for node in nodes:
            title = node.get("title")
            if title is not None:
                # First page with a given title wins (titles are ~unique in Roam).
                self.by_title.setdefault(title.lower(), node)
            uid = node.get("uid")
            if uid:
                self.by_uid[uid] = node
            children = node.get("children")
            if children:
                self._index(children)

    def _build_backlinks(self, pages: list[dict]) -> None:
        for page in pages:
            title = page.get("title")
            if not title:
                continue
            for uid in set(_collect_ref_uids(page)):
                self.backlinks.setdefault(uid, set()).add(title)

    def outgoing_links(self, page: dict) -> list[str]:
        """Titles of pages this page references, deduped and sorted."""
        own_title = page.get("title")
        titles = set()
        for uid in _collect_ref_uids(page):
            node = self.by_uid.get(uid)
            target = node.get("title") if node else None
            if target and target != own_title:
                titles.add(target)
        return sorted(titles, key=str.lower)

    def incoming_links(self, page: dict) -> list[str]:
        """Titles of pages that reference this page, deduped and sorted."""
        titles = self.backlinks.get(page.get("uid", ""), set())
        return sorted(titles - {page.get("title")}, key=str.lower)

    def find_page(self, query: str) -> tuple[dict | None, str | None]:
        """Return (page, fuzzy_match_title).

        fuzzy_match_title is None on an exact match, otherwise the title that
        was matched fuzzily so the caller can flag it.
        """
        page = self.by_title.get(query.strip().lower())
        if page is not None:
            return page, None
        # Fuzzy fallback against all titles.
        candidates = difflib.get_close_matches(
            query.strip().lower(), self.by_title.keys(), n=1, cutoff=0.6
        )
        if candidates:
            matched = self.by_title[candidates[0]]
            return matched, matched.get("title")
        return None, None


def _collect_ref_uids(node: dict) -> list[str]:
    """All ref-target uids found in this node and its descendants."""
    uids = [ref["uid"] for ref in (node.get("refs") or []) if ref.get("uid")]
    for child in node.get("children", []):
        uids.extend(_collect_ref_uids(child))
    return uids


# --- Text cleaning -----------------------------------------------------------

# Compiled once; applied in order to strip Roam/markdown markup to plain words.
_PAGE_LINK = re.compile(r"\[\[([^\[\]]+)\]\]")          # [[Page]]
_TAG_BRACKET = re.compile(r"#\[\[([^\[\]]+)\]\]")        # #[[Tag]]
_TAG_BARE = re.compile(r"#([\w/-]+)")                    # #tag
_MD_LINK = re.compile(r"\[([^\]]*)\]\((?!\()[^)]*\)")    # [text](url) -> text
_BOLD = re.compile(r"\*\*([^*]+)\*\*")
_ITALIC = re.compile(r"__([^_]+)__")
_HIGHLIGHT = re.compile(r"\^\^([^^]+)\^\^")
_STRIKE = re.compile(r"~~([^~]+)~~")
_TODO = re.compile(r"\{\{\[\[TODO\]\]\}\}")
_DONE = re.compile(r"\{\{\[\[DONE\]\]\}\}")
_CURLY = re.compile(r"\{\{([^}]*)\}\}")                  # other {{...}} renders
_BLOCK_REF = re.compile(r"\(\(([\w-]+)\)\)")             # ((uid))
_ORPHAN_MARKS = re.compile(r"\*\*|\^\^|~~|__")           # leftover unclosed markers


def clean_text(raw: str, graph: Graph, _seen: set[str] | None = None) -> str:
    """Turn a raw Roam block string into plain text.

    Resolves ((uid)) block references inline (with a recursion guard) and
    strips link/tag/markdown markup down to the underlying words.
    """
    if not raw:
        return ""
    _seen = _seen if _seen is not None else set()

    def _resolve_ref(match: re.Match) -> str:
        uid = match.group(1)
        if uid in _seen:
            return ""  # cycle guard
        node = graph.by_uid.get(uid)
        if node is None:
            return ""
        _seen.add(uid)
        return clean_text(node.get("string", ""), graph, _seen)

    text = _BLOCK_REF.sub(_resolve_ref, raw)
    text = _TODO.sub("[ ]", text)
    text = _DONE.sub("[x]", text)
    text = _TAG_BRACKET.sub(r"\1", text)
    text = _PAGE_LINK.sub(r"\1", text)
    text = _MD_LINK.sub(r"\1", text)
    text = _BOLD.sub(r"\1", text)
    text = _ITALIC.sub(r"\1", text)
    text = _HIGHLIGHT.sub(r"\1", text)
    text = _STRIKE.sub(r"\1", text)
    text = _CURLY.sub(r"\1", text)
    text = _TAG_BARE.sub(r"\1", text)
    text = _ORPHAN_MARKS.sub("", text)
    return text.strip()


# --- Page rendering ----------------------------------------------------------


def render_page(page: dict, graph: Graph) -> str:
    """Render a page node and its block tree as plain indented text."""
    lines: list[str] = []
    title = page.get("title") or page.get("string") or "(untitled)"
    lines.append(title)
    lines.append("=" * len(title))
    _render_children(page.get("children", []), graph, 0, lines)
    _render_link_section("Outgoing links", graph.outgoing_links(page), lines)
    _render_link_section("Incoming links", graph.incoming_links(page), lines)
    return "\n".join(lines)


def _render_link_section(heading: str, titles: list[str], lines: list[str]) -> None:
    lines.append("")
    lines.append(heading)
    lines.append("-" * len(heading))
    if titles:
        lines.extend(f"- {t}" for t in titles)
    else:
        lines.append("(none)")


def _render_children(
    children: list[dict], graph: Graph, depth: int, lines: list[str]
) -> None:
    for child in children:
        text = clean_text(child.get("string", ""), graph)
        if text:
            for i, line in enumerate(text.splitlines() or [""]):
                prefix = INDENT * depth + ("- " if i == 0 else INDENT)
                lines.append(prefix + line)
        else:
            # Empty block but may still have children; keep the indent level.
            lines.append(INDENT * depth + "-")
        _render_children(child.get("children", []), graph, depth + 1, lines)


# --- File output -------------------------------------------------------------


def safe_filename(title: str) -> str:
    name = re.sub(r"[^\w\s-]", "_", title).strip().replace(" ", "_")
    return (name or "page")[:120] + ".txt"


def write_output(title: str, content: str) -> Path:
    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / safe_filename(title)
    path.write_text(content + "\n", encoding="utf-8")
    return path


# --- Loading -----------------------------------------------------------------


def load_graph() -> Graph:
    json_files = sorted(INPUT_DIR.glob("*.json"))
    if not json_files:
        sys.exit(f"No .json graph file found in {INPUT_DIR}/")
    path = json_files[0]
    print(f"Loading graph from {path.name} ...")
    data = json.loads(path.read_text(encoding="utf-8"))
    graph = Graph(data)
    print(f"Loaded {len(graph.by_title):,} pages, {len(graph.by_uid):,} blocks.\n")
    return graph


# --- Interactive loop --------------------------------------------------------


def main() -> None:
    graph = load_graph()
    print("Enter a page title to look it up. Press Enter on an empty line to quit.\n")
    while True:
        try:
            query = input("page title> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not query:
            break

        page, fuzzy_title = graph.find_page(query)
        if page is None:
            print(f"  No page found matching {query!r}.\n")
            continue

        if fuzzy_title is not None:
            print(
                f"  ⚠ No exact match for {query!r}. "
                f"Showing closest match: {fuzzy_title!r}\n"
            )

        rendered = render_page(page, graph)
        print(rendered)
        out_path = write_output(page.get("title") or query, rendered)
        print(f"\n  (written to {out_path.relative_to(ROOT)})\n")

    print("Goodbye.")


if __name__ == "__main__":
    main()
