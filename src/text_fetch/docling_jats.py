"""Serialize IBM Granite-Docling DocTags/DocLang page outputs to ADR 0003 JATS XML.

This module uses only the Python standard library and ``lxml`` so it can be
tested and reused without heavy ML dependencies installed.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from lxml import etree

from .corpus import CorpusFileError
from .corpus_pdf import _is_prose, _labeled_abstract, _summary_blocks, _usable_title

# XML 1.0 forbidden control characters / surrogates.
_INVALID_XML = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")

# Standard XML 1.0 named and numeric character entities (single-pass decode).
_XML_ENTITY_RE = re.compile(r"&(lt|gt|amp|quot|apos|#\d+|#x[0-9a-fA-F]+);")
_XML_NAMED_ENTITIES: dict[str, str] = {
    "lt": "<",
    "gt": ">",
    "amp": "&",
    "quot": '"',
    "apos": "'",
}

# Model end-of-sequence / special tokens and spatial bounding-box tokens.
_SPECIAL_TOKENS_RE = re.compile(
    r"(?:<end_of_utterance>|<\|end_of_text\|>|<\|im_end\|>|</s>|<pad>|<bos>|<eos>)",
    re.I,
)
_LOC_TOKEN_RE = re.compile(r"<loc_\d+\s*/?>", re.I)

# Outer wrapper emitted by Granite-Docling 258M (<doctag>) and V2 (<doclang>).
_ROOT_WRAPPER_RE = re.compile(
    r"<(?:doctag|doctags|doclang)\b[^>]*>(.*?)(?:</(?:doctag|doctags|doclang)>|$)",
    re.I | re.S,
)

# Container wrapper tags whose children should be flattened during block parsing.
_CONTAINER_TAGS = frozenset({"unordered_list", "ordered_list", "list_group", "table"})

# Known DocTags / DocLang block-level tags recognized by our tag-aware scanner.
_BLOCK_TAG_NAMES = (
    "title",
    "document_title",
    "section_header_level_0",
    "section_header_level_1",
    "section_header_level_2",
    "section_header_level_3",
    "section_header_level_4",
    "section_header_level_5",
    "section_header_level_6",
    "section_header",
    "text",
    "paragraph",
    "list_item",
    "code",
    "footnote",
    "formula",
    "otsl",
    "caption",
    "page_header",
    "page_footer",
    "picture",
    "chart",
    "table",
    "unordered_list",
    "ordered_list",
    "list_group",
)
_BLOCK_TAG_RE = re.compile(
    r"<(/?)(" + "|".join(_BLOCK_TAG_NAMES) + r")\b[^>]*?(/?)>",
    re.I,
)

# Which block tags may legally appear nested inside another block tag.
# Any other opening block tag implicitly closes an unclosed parent tag so a
# dropped closing tag from the VLM never swallows the rest of the page.
_INLINE_PARENT_NESTED = frozenset({"formula"})
_ALLOWED_NESTED_TAGS: dict[str, frozenset[str]] = {
    "title": _INLINE_PARENT_NESTED,
    "document_title": _INLINE_PARENT_NESTED,
    "section_header_level_0": _INLINE_PARENT_NESTED,
    "section_header_level_1": _INLINE_PARENT_NESTED,
    "section_header_level_2": _INLINE_PARENT_NESTED,
    "section_header_level_3": _INLINE_PARENT_NESTED,
    "section_header_level_4": _INLINE_PARENT_NESTED,
    "section_header_level_5": _INLINE_PARENT_NESTED,
    "section_header_level_6": _INLINE_PARENT_NESTED,
    "section_header": _INLINE_PARENT_NESTED,
    "text": _INLINE_PARENT_NESTED,
    "paragraph": _INLINE_PARENT_NESTED,
    "list_item": _INLINE_PARENT_NESTED,
    "footnote": _INLINE_PARENT_NESTED,
    "caption": _INLINE_PARENT_NESTED,
    "otsl": frozenset({"caption", "formula"}),
    "picture": frozenset({"caption", "otsl", "text", "paragraph", "formula"}),
    "chart": frozenset({"caption", "otsl", "text", "paragraph", "formula"}),
    "formula": frozenset(),
    "code": frozenset(),
    "page_header": frozenset(),
    "page_footer": frozenset(),
}

# Inline formula markup inside a text/list_item/caption/title block.
_INLINE_FORMULA_TAG_RE = re.compile(
    r"(?:<inline\b[^>]*>\s*)?<formula\b[^>]*>(.*?)</formula>(?:\s*</inline>)?",
    re.I | re.S,
)
# Raw LaTeX inline delimiters ($...$ or \(...\)) inside prose.
# Avoids matching currency values/ranges such as "$50 and $20", "$10-$20",
# or "($100)/($200)".
_RAW_INLINE_MATH_RE = re.compile(
    r"(?<!\\)\$(?!\$)(?!\s)"
    r"(?![0-9]+(?:[.,][0-9]+)*(?:[KMBTkmbt])?(?:[\s,.;:)\]\-–—/]|$))"
    r"([^$\n]+?(?<!\s))\$(?!\$|\d)"
    r"|\\\((.+?)\\\)",
    re.S,
)
# Strip any leftover unknown DocTags tags inside text runs while preserving raw
# mathematical inequalities like "a < b" (which have a space/digit after '<').
_RESIDUAL_DOCTAG_RE = re.compile(
    r"</?(?:inline|loc_\d+|doctag|doctags|doclang|picture|chart|document_index|"
    r"checkbox_selected|checkbox_unselected|key_value_region|form|smiles|"
    r"unordered_list|ordered_list|list_group)\b[^>]*>",
    re.I,
)

# OTSL table cell/row tokens (both <fcel/> and <fcel> forms) and optional closers.
_OTSL_TOKEN_RE = re.compile(
    r"<(ched|rhed|srow|fcel|ecel|lcel|ucel|xcel|nl)\s*/?>",
    re.I,
)
_OTSL_CLOSE_RE = re.compile(
    r"</(?:ched|rhed|srow|fcel|ecel|lcel|ucel|xcel|nl)\s*>",
    re.I,
)
_CAPTION_INSIDE_RE = re.compile(r"<caption\b[^>]*>(.*?)</caption>", re.I | re.S)
_OTSL_INSIDE_RE = re.compile(r"<otsl\b[^>]*>(.*?)</otsl>", re.I | re.S)
_ABSTRACT_HEADING_RE = re.compile(r"^abstract\s*[:.\-–—]?$", re.I)


@dataclass(frozen=True)
class InlineFormula:
    """Inline LaTeX expression embedded within a paragraph or table cell."""

    latex: str


TextPart = str | InlineFormula


@dataclass(frozen=True)
class TableCell:
    """Single resolved cell in a parsed OTSL table."""

    parts: tuple[TextPart, ...]
    is_header: bool = False
    colspan: int = 1
    rowspan: int = 1

    @property
    def plain_text(self) -> str:
        return _parts_to_plain_text(self.parts)


@dataclass(frozen=True)
class ParsedTable:
    """Structured table extracted from OTSL markup."""

    header_rows: tuple[tuple[TableCell, ...], ...] = ()
    body_rows: tuple[tuple[TableCell, ...], ...] = ()

    @property
    def is_empty(self) -> bool:
        return not any(self.header_rows) and not any(self.body_rows)


@dataclass(frozen=True)
class TitleBlock:
    """Explicit document title emitted by Granite-Docling."""

    text: str


@dataclass(frozen=True)
class HeadingBlock:
    """Section heading with nesting level (1..7)."""

    level: int
    text: str


@dataclass(frozen=True)
class ParagraphBlock:
    """Body text, list item, code block, footnote, or standalone caption."""

    parts: tuple[TextPart, ...]
    role: Literal["text", "list_item", "code", "footnote", "caption"] = "text"

    @property
    def plain_text(self) -> str:
        return _parts_to_plain_text(self.parts)


@dataclass(frozen=True)
class DisplayFormulaBlock:
    """Standalone display equation in LaTeX."""

    latex: str


@dataclass(frozen=True)
class TableBlock:
    """Structured table with optional caption."""

    table: ParsedTable
    caption: str | None = None


@dataclass(frozen=True)
class PageFurnitureBlock:
    """Running page header or footer (excluded from excerpts and body prose)."""

    kind: Literal["header", "footer"]
    text: str


DoclingBlock = (
    TitleBlock
    | HeadingBlock
    | ParagraphBlock
    | DisplayFormulaBlock
    | TableBlock
    | PageFurnitureBlock
)


@dataclass(frozen=True)
class ParsedDoclingPage:
    """Structured blocks parsed from a single physical page's DocTags output."""

    page_number: int
    blocks: tuple[DoclingBlock, ...] = field(default_factory=tuple)


def _unescape_xml_entities(text: str) -> str:
    """Single-pass decode of XML 1.0 named and numeric character entities."""
    if "&" not in text:
        return text

    def _replace(match: re.Match[str]) -> str:
        token = match.group(1)
        if token in _XML_NAMED_ENTITIES:
            return _XML_NAMED_ENTITIES[token]
        try:
            codepoint = (
                int(token[2:], 16)
                if token.startswith(("#x", "#X"))
                else int(token[1:], 10)
            )
            if 0 < codepoint <= 0x10FFFF:
                ch = chr(codepoint)
                return "" if _INVALID_XML.fullmatch(ch) else ch
        except ValueError:
            pass
        return match.group(0)

    return _XML_ENTITY_RE.sub(_replace, text)


def _clean_text(text: str, *, allow_inline_formula: bool = True) -> str:
    if allow_inline_formula and "<formula" in text.lower():
        text = _INLINE_FORMULA_TAG_RE.sub(
            lambda m: _format_inline_latex(m.group(1)), text
        )
    cleaned = _INVALID_XML.sub("", text)
    cleaned = _SPECIAL_TOKENS_RE.sub("", cleaned)
    cleaned = _LOC_TOKEN_RE.sub("", cleaned)
    cleaned = _RESIDUAL_DOCTAG_RE.sub("", cleaned)
    cleaned = _unescape_xml_entities(cleaned)
    cleaned = _INVALID_XML.sub("", cleaned)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"(?<=\w)-\n(?=\w)", "-", cleaned).replace("\u00ad\n", "")
    return " ".join(cleaned.split())


def _has_unescaped_dollar(text: str) -> bool:
    return bool(re.search(r"(?<!\\)\$", text))


def _normalize_latex_inner(expr: str) -> str:
    """Clean a LaTeX string, decode XML entities, and strip outer math delimiters."""
    cleaned = _INVALID_XML.sub("", expr)
    cleaned = _SPECIAL_TOKENS_RE.sub("", cleaned)
    cleaned = _LOC_TOKEN_RE.sub("", cleaned)
    cleaned = _unescape_xml_entities(cleaned)
    cleaned = _INVALID_XML.sub("", cleaned).strip()
    # Unwrap outer delimiters so callers can apply canonical $...$ or $$...$$.
    while cleaned:
        if len(cleaned) > 4 and (
            (cleaned.startswith("$$") and cleaned.endswith("$$"))
            or (cleaned.startswith(r"\[") and cleaned.endswith(r"\]"))
            or (cleaned.startswith(r"\(") and cleaned.endswith(r"\)"))
        ):
            cleaned = cleaned[2:-2].strip()
        elif (
            cleaned.startswith("$")
            and cleaned.endswith("$")
            and not cleaned.startswith("$$")
            and len(cleaned) > 2
            and not _has_unescaped_dollar(cleaned[1:-1])
        ):
            cleaned = cleaned[1:-1].strip()
        else:
            break
    return " ".join(cleaned.split())


def _format_inline_latex(expr: str) -> str:
    inner = _normalize_latex_inner(expr)
    return f"${inner}$" if inner else ""


def _format_display_latex(expr: str) -> str:
    inner = _normalize_latex_inner(expr)
    return f"$${inner}$$" if inner else ""


def _split_raw_inline_math(text: str) -> list[TextPart]:
    """Split a text run into plain text strings and ``InlineFormula`` items."""
    parts: list[TextPart] = []
    pos = 0
    for match in _RAW_INLINE_MATH_RE.finditer(text):
        before = _unescape_xml_entities(text[pos : match.start()])
        if before:
            parts.append(before)
        raw_expr = match.group(1) if match.group(1) is not None else match.group(2)
        formatted = _format_inline_latex(raw_expr)
        if formatted:
            parts.append(InlineFormula(formatted))
        pos = match.end()
    tail = _unescape_xml_entities(text[pos:])
    if tail:
        parts.append(tail)
    return parts


def _parse_inline_parts(raw: str) -> tuple[TextPart, ...]:
    """Parse prose containing optional ``<formula>`` tags or ``$...$`` math."""
    raw = _INVALID_XML.sub("", raw)
    raw = _SPECIAL_TOKENS_RE.sub("", raw)
    raw = _LOC_TOKEN_RE.sub("", raw)

    segments: list[TextPart] = []
    pos = 0
    for match in _INLINE_FORMULA_TAG_RE.finditer(raw):
        before = _RESIDUAL_DOCTAG_RE.sub("", raw[pos : match.start()])
        if before:
            segments.extend(_split_raw_inline_math(before))
        formatted = _format_inline_latex(match.group(1))
        if formatted:
            segments.append(InlineFormula(formatted))
        pos = match.end()
    after = _RESIDUAL_DOCTAG_RE.sub("", raw[pos:])
    if after:
        segments.extend(_split_raw_inline_math(after))

    # Normalize whitespace on text segments while preserving single spaces
    # around inline formulas.
    normalized: list[TextPart] = []
    for idx, part in enumerate(segments):
        if isinstance(part, InlineFormula):
            normalized.append(part)
            continue
        collapsed = re.sub(r"\s+", " ", _INVALID_XML.sub("", part))
        if idx == 0:
            collapsed = collapsed.lstrip()
        if idx == len(segments) - 1:
            collapsed = collapsed.rstrip()
        if collapsed:
            normalized.append(collapsed)

    # Drop leading/trailing whitespace-only fragments if formulas were empty.
    while normalized and isinstance(normalized[0], str) and not normalized[0].strip():
        normalized.pop(0)
    while normalized and isinstance(normalized[-1], str) and not normalized[-1].strip():
        normalized.pop()
    return tuple(normalized)


def _parts_to_plain_text(parts: Sequence[TextPart]) -> str:
    chunks = [p.latex if isinstance(p, InlineFormula) else p for p in parts]
    return " ".join("".join(chunks).split())


def parse_otsl_table(otsl_content: str) -> tuple[ParsedTable, str | None]:
    """Parse an OTSL ``<otsl>`` body into a structured ``ParsedTable`` + caption."""
    embedded_caption: str | None = None

    def _capture_caption(match: re.Match[str]) -> str:
        nonlocal embedded_caption
        text = _clean_text(match.group(1))
        if text and embedded_caption is None:
            embedded_caption = text
        return ""

    body = _CAPTION_INSIDE_RE.sub(_capture_caption, otsl_content)
    body = _OTSL_CLOSE_RE.sub("", body)
    body = _LOC_TOKEN_RE.sub("", _SPECIAL_TOKENS_RE.sub("", body))

    matches = list(_OTSL_TOKEN_RE.finditer(body))
    if not matches:
        fallback = _parse_inline_parts(body)
        if not fallback:
            return ParsedTable(), embedded_caption
        return (
            ParsedTable(body_rows=((TableCell(parts=fallback),),)),
            embedded_caption,
        )

    raw_rows: list[list[tuple[str, tuple[TextPart, ...]]]] = []
    current_row: list[tuple[str, tuple[TextPart, ...]]] = []

    for idx, match in enumerate(matches):
        token = match.group(1).lower()
        next_start = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        cell_raw = body[match.end() : next_start]
        if token == "nl":
            if current_row:
                raw_rows.append(current_row)
                current_row = []
            continue
        parts = (
            ()
            if token in {"ecel", "lcel", "ucel", "xcel"}
            else _parse_inline_parts(cell_raw)
        )
        current_row.append((token, parts))

    if current_row:
        raw_rows.append(current_row)

    if not raw_rows:
        return ParsedTable(), embedded_caption

    num_cols = max(len(row) for row in raw_rows)
    if num_cols == 0:
        return ParsedTable(), embedded_caption

    grid: list[list[tuple[str, tuple[TextPart, ...]]]] = [
        row + [("ecel", ())] * (num_cols - len(row)) for row in raw_rows
    ]
    num_rows = len(grid)
    # Track which coordinates are covered by an earlier cell's span and whether
    # that covering origin cell was a column header.
    covered: dict[tuple[int, int], bool] = {}
    resolved_rows: list[tuple[bool, tuple[TableCell, ...]]] = []

    for r in range(num_rows):
        row_cells: list[TableCell] = []
        row_has_ched = False
        row_all_header_like = True
        row_has_covered = False
        row_covered_all_header = True
        for c in range(num_cols):
            if (r, c) in covered:
                row_has_covered = True
                if not covered[(r, c)]:
                    row_covered_all_header = False
                continue
            token, parts = grid[r][c]
            if token in {"lcel", "ucel", "xcel"}:
                # Orphan continuation token without a valid origin cell.
                continue

            colspan = 1
            while c + colspan < num_cols and grid[r][c + colspan][0] == "lcel":
                colspan += 1

            rowspan = 1
            while r + rowspan < num_rows and grid[r + rowspan][c][0] == "ucel":
                rowspan += 1

            is_header = token in {"ched", "rhed", "srow"}
            is_col_header = token in {"ched", "srow"}
            for dr in range(rowspan):
                for dc in range(colspan):
                    if dr == 0 and dc == 0:
                        continue
                    covered[(r + dr, c + dc)] = is_col_header

            if token == "ched":
                row_has_ched = True
            if token not in {"ched", "srow", "ecel"}:
                row_all_header_like = False

            row_cells.append(
                TableCell(
                    parts=parts,
                    is_header=is_header,
                    colspan=colspan,
                    rowspan=rowspan,
                )
            )
        if row_cells:
            is_thead_row = row_has_ched and row_all_header_like
            resolved_rows.append((is_thead_row, tuple(row_cells)))
        elif row_has_covered:
            # Preserve covered-only spanned rows so rowspan indices and the
            # <thead>/<tbody> boundary stay accurately aligned.
            resolved_rows.append((row_covered_all_header, ()))

    # Determine leading <thead> rows, ensuring no cell's rowspan crosses the
    # <thead> / <tbody> boundary (which is invalid in JATS/HTML tables).
    thead_count = 0
    for is_thead_row, _ in resolved_rows:
        if is_thead_row:
            thead_count += 1
        else:
            break

    while thead_count > 0:
        crosses_boundary = any(
            r + cell.rowspan > thead_count
            for r in range(thead_count)
            for cell in resolved_rows[r][1]
        )
        if not crosses_boundary:
            break
        thead_count -= 1

    header_rows = [cells for _, cells in resolved_rows[:thead_count]]
    body_rows = [cells for _, cells in resolved_rows[thead_count:]]

    return (
        ParsedTable(
            header_rows=tuple(header_rows),
            body_rows=tuple(body_rows),
        ),
        embedded_caption,
    )


def linearize_table(table: ParsedTable) -> list[str]:
    """Return Markdown-style linearized rows for excerpt/fallback summaries."""
    lines: list[str] = []
    for row in (*table.header_rows, *table.body_rows):
        cells = [cell.plain_text for cell in row]
        if any(cells):
            lines.append(" | ".join(cells))
    return lines


def parse_docling_page(raw_doctags: str, *, page_number: int = 1) -> ParsedDoclingPage:
    """Parse one page of Granite-Docling DocTags/DocLang output into blocks."""
    cleaned = _INVALID_XML.sub("", raw_doctags)
    cleaned = _SPECIAL_TOKENS_RE.sub("", cleaned)
    root_match = _ROOT_WRAPPER_RE.search(cleaned)
    content = root_match.group(1) if root_match else cleaned

    # Scan top-level block tags, handling allowed nesting (e.g., <formula>
    # inside <text>, <caption> inside <otsl>) while implicitly closing unclosed
    # block tags whenever a non-nestable sibling block tag opens.
    raw_items: list[tuple[str, str]] = []
    matches = list(_BLOCK_TAG_RE.finditer(content))

    idx = 0
    while idx < len(matches):
        m = matches[idx]
        is_closing = bool(m.group(1))
        tag = m.group(2).lower()
        is_self_closing = bool(m.group(3))
        if is_closing or is_self_closing or tag in _CONTAINER_TAGS:
            idx += 1
            continue

        allowed_children = _ALLOWED_NESTED_TAGS.get(tag, frozenset())
        end_idx = idx + 1
        inner_end = len(content)
        closed_explicitly = False
        while end_idx < len(matches):
            nm = matches[end_idx]
            ntag = nm.group(2).lower()
            n_closing = bool(nm.group(1))
            n_self = bool(nm.group(3))
            if n_closing and ntag == tag:
                inner_end = nm.start()
                closed_explicitly = True
                break
            if (
                not n_closing
                and not n_self
                and ntag not in allowed_children
                and ntag not in _CONTAINER_TAGS
            ):
                # Implicitly close unclosed parent tag before sibling block opens.
                inner_end = nm.start()
                break
            end_idx += 1

        inner = content[m.end() : inner_end]
        raw_items.append((tag, inner))
        if closed_explicitly:
            idx = end_idx + 1
        elif end_idx < len(matches):
            idx = end_idx
        else:
            idx = len(matches)

    # Fallback if the VLM emitted plain text with no DocTags markup at all.
    if not raw_items:
        fallback_parts = _parse_inline_parts(content)
        if fallback_parts:
            return ParsedDoclingPage(
                page_number=page_number,
                blocks=(ParagraphBlock(parts=fallback_parts, role="text"),),
            )
        return ParsedDoclingPage(page_number=page_number, blocks=())

    blocks: list[DoclingBlock] = []
    pending_caption: str | None = None

    for item_idx, (tag, inner) in enumerate(raw_items):
        next_tag = raw_items[item_idx + 1][0] if item_idx + 1 < len(raw_items) else None

        if tag in {"picture", "chart"}:
            # Flush any earlier pending caption before processing a figure/chart
            # so a figure caption never leaks onto a later table.
            if pending_caption is not None:
                blocks.append(ParagraphBlock(parts=(pending_caption,), role="caption"))
                pending_caption = None

            cap_match = _CAPTION_INSIDE_RE.search(inner)
            cap_text = _clean_text(cap_match.group(1)) if cap_match else ""
            otsl_match = _OTSL_INSIDE_RE.search(inner)
            if otsl_match:
                parsed_table, embedded_caption = parse_otsl_table(otsl_match.group(1))
                caption = embedded_caption or cap_text or None
                if not parsed_table.is_empty:
                    blocks.append(TableBlock(table=parsed_table, caption=caption))
                elif caption:
                    blocks.append(ParagraphBlock(parts=(caption,), role="caption"))
            elif cap_text:
                blocks.append(ParagraphBlock(parts=(cap_text,), role="caption"))
            continue

        if tag == "caption":
            cap_text = _clean_text(inner)
            if not cap_text:
                continue
            # Prefer attaching to an upcoming table if the next block is <otsl>;
            # otherwise attach retroactively to an immediately preceding uncaptioned table.
            if (
                next_tag != "otsl"
                and blocks
                and isinstance(blocks[-1], TableBlock)
                and blocks[-1].caption is None
            ):
                prev_table = blocks[-1]
                blocks[-1] = TableBlock(table=prev_table.table, caption=cap_text)
            else:
                pending_caption = (
                    f"{pending_caption} {cap_text}" if pending_caption else cap_text
                )
            continue

        if tag == "otsl":
            parsed_table, embedded_caption = parse_otsl_table(inner)
            caption = embedded_caption or pending_caption
            pending_caption = None
            if not parsed_table.is_empty:
                blocks.append(TableBlock(table=parsed_table, caption=caption))
            elif caption:
                blocks.append(ParagraphBlock(parts=(caption,), role="caption"))
            continue

        # Any non-table block flushes a pending caption as a standalone caption paragraph.
        if pending_caption is not None:
            blocks.append(ParagraphBlock(parts=(pending_caption,), role="caption"))
            pending_caption = None

        if tag in {"title", "document_title"}:
            text = _clean_text(inner)
            if text:
                blocks.append(TitleBlock(text=text))
        elif tag.startswith("section_header"):
            text = _clean_text(inner)
            if text:
                level_match = re.search(r"(\d+)$", tag)
                # Map level_0..level_6 -> 1..7 so level_0 stays above level_1.
                level = (
                    max(1, min(7, int(level_match.group(1)) + 1)) if level_match else 2
                )
                blocks.append(HeadingBlock(level=level, text=text))
        elif tag == "formula":
            latex = _format_display_latex(inner)
            if latex:
                blocks.append(DisplayFormulaBlock(latex=latex))
        elif tag == "page_header":
            text = _clean_text(inner)
            if text:
                blocks.append(PageFurnitureBlock(kind="header", text=text))
        elif tag == "page_footer":
            text = _clean_text(inner)
            if text:
                blocks.append(PageFurnitureBlock(kind="footer", text=text))
        elif tag in {"text", "paragraph", "list_item", "code", "footnote"}:
            role: Literal["text", "list_item", "code", "footnote"] = (
                "text" if tag == "paragraph" else tag  # type: ignore[assignment]
            )
            if role == "code":
                code_text = _clean_text(inner, allow_inline_formula=False)
                if code_text:
                    blocks.append(ParagraphBlock(parts=(code_text,), role="code"))
            else:
                parts = _parse_inline_parts(inner)
                if parts:
                    blocks.append(ParagraphBlock(parts=parts, role=role))

    if pending_caption is not None:
        blocks.append(ParagraphBlock(parts=(pending_caption,), role="caption"))

    return ParsedDoclingPage(page_number=page_number, blocks=tuple(blocks))


def _append_parts(parent: etree._Element, parts: Sequence[TextPart]) -> None:
    """Attach mixed plain-text strings and ``<inline-formula><tex-math>`` children."""
    last_elem: etree._Element | None = None
    for part in parts:
        if isinstance(part, InlineFormula):
            formula_el = etree.SubElement(parent, "inline-formula")
            tex_el = etree.SubElement(formula_el, "tex-math")
            tex_el.text = part.latex
            last_elem = formula_el
        else:
            if last_elem is None:
                parent.text = (parent.text or "") + part
            else:
                last_elem.tail = (last_elem.tail or "") + part


def _append_table(parent: etree._Element, block: TableBlock, table_number: int) -> None:
    """Emit a JATS ``<table-wrap>`` with optional caption and structured ``<table>``."""
    wrap = etree.SubElement(parent, "table-wrap", {"id": f"table-{table_number}"})
    if block.caption:
        cap = etree.SubElement(wrap, "caption")
        etree.SubElement(cap, "p").text = block.caption
    table_el = etree.SubElement(wrap, "table")

    def _emit_rows(container_tag: str, rows: Sequence[tuple[TableCell, ...]]) -> None:
        if not rows:
            return
        group = etree.SubElement(table_el, container_tag)
        for row in rows:
            tr = etree.SubElement(group, "tr")
            for cell in row:
                cell_tag = "th" if cell.is_header else "td"
                attrs: dict[str, str] = {}
                if cell.colspan > 1:
                    attrs["colspan"] = str(cell.colspan)
                if cell.rowspan > 1:
                    attrs["rowspan"] = str(cell.rowspan)
                cell_el = etree.SubElement(tr, cell_tag, attrs)
                if cell.parts:
                    _append_parts(cell_el, cell.parts)

    _emit_rows("thead", block.table.header_rows)
    _emit_rows("tbody", block.table.body_rows)


def _select_title(
    pages: Sequence[ParsedDoclingPage],
    source: Path,
    metadata_title: str | None = None,
) -> str:
    for page in pages:
        for block in page.blocks:
            if isinstance(block, TitleBlock) and (title := _usable_title(block.text)):
                return title
    if metadata_title and (title := _usable_title(metadata_title)):
        return title
    for page in pages:
        for block in page.blocks:
            if (
                isinstance(block, HeadingBlock)
                and not _ABSTRACT_HEADING_RE.match(block.text)
                and (title := _usable_title(block.text))
            ):
                return title
    return source.stem


def _select_summary(
    title: str, pages: Sequence[ParsedDoclingPage]
) -> tuple[str | None, list[str]]:
    """Prefer a labeled abstract, else build a policy-friendly opening excerpt."""
    # 1. Explicit "Abstract" heading followed by paragraph blocks.
    collecting_abstract = False
    abstract_parts: list[str] = []
    for page in pages:
        for block in page.blocks:
            if isinstance(block, PageFurnitureBlock):
                continue
            if isinstance(block, HeadingBlock):
                if _ABSTRACT_HEADING_RE.match(block.text):
                    collecting_abstract = True
                    continue
                if collecting_abstract and abstract_parts:
                    return " ".join(abstract_parts), []
                if collecting_abstract:
                    collecting_abstract = False
            elif isinstance(block, ParagraphBlock) and collecting_abstract:
                if block.role in {"text", "list_item"}:
                    text = block.plain_text
                    if text:
                        abstract_parts.append(text)
                elif abstract_parts:
                    return " ".join(abstract_parts), []
            elif collecting_abstract and abstract_parts:
                return " ".join(abstract_parts), []
    if abstract_parts:
        return " ".join(abstract_parts), []

    # 2. Inline-labeled abstract or prose excerpt via corpus_pdf heuristics.
    page_text_lists: list[list[str]] = []
    fallback_candidates: list[str] = []
    for page in pages:
        page_boxes: list[str] = []
        for block in page.blocks:
            if isinstance(block, PageFurnitureBlock):
                continue
            if isinstance(block, ParagraphBlock):
                text = block.plain_text
                if text:
                    page_boxes.append(text)
                    fallback_candidates.append(text)
            elif isinstance(block, HeadingBlock):
                if block.text.casefold() != title.casefold():
                    page_boxes.append(block.text)
                    fallback_candidates.append(block.text)
            elif isinstance(block, TableBlock):
                if block.caption:
                    fallback_candidates.append(block.caption)
                fallback_candidates.extend(linearize_table(block.table)[:3])
            elif isinstance(block, DisplayFormulaBlock):
                fallback_candidates.append(block.latex)
        page_text_lists.append(page_boxes)

    candidates = [
        box
        for page_boxes in page_text_lists
        for box in _summary_blocks(page_boxes, title)
    ]
    if abstract := _labeled_abstract(candidates):
        return abstract, []
    for box in candidates:
        if _is_prose(box):
            return None, [box]
    return None, candidates or fallback_candidates


def _page_has_content(page: ParsedDoclingPage) -> bool:
    return any(not isinstance(b, PageFurnitureBlock) for b in page.blocks)


def docling_pages_to_jats(
    page_doctags: Sequence[str],
    source: Path,
    *,
    metadata_title: str | None = None,
) -> bytes:
    """Convert per-page Granite-Docling DocTags/DocLang strings into JATS XML.

    Emits the ADR 0003 JATS contract:
    - ``<article-id pub-id-type="publisher-id" specific-use="corpus-source">``
    - ``<article-title>`` and ``<abstract>`` (or ``abstract-type="excerpt"``)
    - ``<sec sec-type="page" id="page-N"><label>N</label>`` per physical page
    - ``<inline-formula><tex-math>$...$</tex-math></inline-formula>``
    - ``<disp-formula><tex-math>$$...$$</tex-math></disp-formula>``
    - ``<table-wrap>`` with optional ``<caption>`` and JATS ``<table>`` cells
    """
    parsed_pages = [
        parse_docling_page(raw, page_number=idx)
        for idx, raw in enumerate(page_doctags, start=1)
    ]
    if not any(_page_has_content(page) for page in parsed_pages):
        raise CorpusFileError(
            "skipped",
            "no extractable text",
            "Granite-Docling extracted no content from PDF.",
        )

    title = _select_title(parsed_pages, source, metadata_title=metadata_title)
    summary, lead = _select_summary(title, parsed_pages)

    body = etree.Element("body")
    table_counter = 0

    for page in parsed_pages:
        page_sec = etree.SubElement(
            body, "sec", {"sec-type": "page", "id": f"page-{page.page_number}"}
        )
        etree.SubElement(page_sec, "label").text = str(page.page_number)

        # Track nested heading sections inside this physical page so every
        # <sec> has at most one <title> and every descendant retains its
        # enclosing <sec sec-type="page"> ancestor for litkit page attribution.
        sections: list[tuple[int, etree._Element]] = [(0, page_sec)]

        for block in page.blocks:
            if isinstance(block, PageFurnitureBlock):
                continue
            if isinstance(block, TitleBlock):
                # Keep non-duplicate title text searchable in page body as well.
                etree.SubElement(sections[-1][1], "p").text = block.text
            elif isinstance(block, HeadingBlock):
                while sections[-1][0] >= block.level:
                    sections.pop()
                subsec = etree.SubElement(sections[-1][1], "sec")
                etree.SubElement(subsec, "title").text = block.text
                sections.append((block.level, subsec))
            elif isinstance(block, ParagraphBlock):
                p_el = etree.SubElement(sections[-1][1], "p")
                _append_parts(p_el, block.parts)
            elif isinstance(block, DisplayFormulaBlock):
                disp = etree.SubElement(sections[-1][1], "disp-formula")
                tex = etree.SubElement(disp, "tex-math")
                tex.text = block.latex
            elif isinstance(block, TableBlock):
                table_counter += 1
                _append_table(sections[-1][1], block, table_counter)

    article = etree.Element("article")
    meta = etree.SubElement(etree.SubElement(article, "front"), "article-meta")
    etree.SubElement(
        meta,
        "article-id",
        {"pub-id-type": "publisher-id", "specific-use": "corpus-source"},
    ).text = source.as_posix()
    titles = etree.SubElement(meta, "title-group")
    etree.SubElement(titles, "article-title").text = title
    abstract_el = etree.SubElement(meta, "abstract")
    if not summary:
        joined_lead = " ".join(lead) if lead else title
        sentences = re.split(r"(?<=[.!?])\s+", joined_lead, maxsplit=3)
        summary = " ".join(" ".join(sentences[:3]).split()[:100])
        abstract_el.set("abstract-type", "excerpt")
    etree.SubElement(abstract_el, "p").text = summary
    article.append(body)

    return etree.tostring(
        article, encoding="UTF-8", xml_declaration=True, pretty_print=True
    )


__all__ = [
    "DisplayFormulaBlock",
    "DoclingBlock",
    "HeadingBlock",
    "InlineFormula",
    "PageFurnitureBlock",
    "ParagraphBlock",
    "ParsedDoclingPage",
    "ParsedTable",
    "TableBlock",
    "TableCell",
    "TitleBlock",
    "docling_pages_to_jats",
    "linearize_table",
    "parse_docling_page",
    "parse_otsl_table",
]
