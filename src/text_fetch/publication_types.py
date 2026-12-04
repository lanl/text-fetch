"""Publication-type labels, source queries, and workspace metadata."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any
from xml.etree import ElementTree

# Keep a retraction notice distinct from the work it retracts. A generic
# Journal Article may be a review and supplies no evidence of primary research.
_ALIASES = {
    "review-article": "review",
    "reviews": "review",
    "research-article": "research-article",
    "original-research": "research-article",
    "original-article": "research-article",
    "retracted-article": "retracted",
    "research-articles": "research-article",
    "published-erratum": "erratum",
    "correction": "erratum",
    "retraction-of-publication": "retraction",
    "retracted-publication": "retracted",
    "case-reports": "case-report",
    "commentary": "comment",
    "perspectives": "perspective",
    "meta-analysis": "meta-analysis",
    "meta-analyses": "meta-analysis",
}
_NATIVE = {
    "erratum": "Published Erratum",
    "retraction": "Retraction of Publication",
    "retracted": "Retracted Publication",
    "case-report": "Case Reports",
}


def normalized_type(label: str) -> str:
    """Return the common spelling of a source or JATS label."""
    name = re.sub(r"[\s_]+", "-", label.strip().casefold())
    return _ALIASES.get(name, name)


def pubmed_labels(record: ElementTree.Element) -> list[str]:
    """Read publication types from journal and book records in PubMed XML."""
    nodes = record.findall(
        "MedlineCitation/Article/PublicationTypeList/PublicationType"
    )
    nodes += record.findall("BookDocument/PublicationTypeList/PublicationType")
    nodes += record.findall("BookDocument/PublicationType")
    return ["".join(node.itertext()).strip() for node in nodes]


def jats_labels(content: str) -> list[str]:
    """Read the article type and journal section headings from the article front."""
    try:
        article = ElementTree.fromstring(content)
    except ElementTree.ParseError:
        return []
    labels = [article.get("article-type", "")]
    categories = article.find("{*}front/{*}article-meta/{*}article-categories")
    if categories is not None:
        headings = {
            "perspective",
            "opinion",
            "comment",
            "review",
            "editorial",
            "erratum",
            "retraction",
            "case-report",
            "research-article",
        }
        for subject in categories.findall(".//{*}subject"):
            label = " ".join("".join(subject.itertext()).split())
            if normalized_type(label) in headings:
                labels.append(label)
    return list(dict.fromkeys(label for label in labels if label))


def type_metadata(source_types: dict[str, list[str]]) -> dict[str, Any]:
    """Keep the original evidence alongside normalized, searchable labels."""
    labels = sorted(
        {
            normalized_type(label)
            for values in source_types.values()
            for label in values
            if label.strip()
        }
    )
    return {
        "publication_types": labels,
        "source_types": source_types,
        "retracted": "retracted" in labels,
    }


def _field_clause(source: str, labels: tuple[str, ...]) -> str:
    terms = []
    for label in labels:
        term = _NATIVE.get(
            label, label.replace("-", " ") if label != "meta-analysis" else label
        )
        terms.append(f'"{term}"[pt]' if source == "pmc" else f'PUB_TYPE:"{term}"')
    return "(" + " OR ".join(terms) + ")"


@dataclass(frozen=True)
class TypeSelection:
    """Apply inclusions together, then each exclusion, then preferred types."""

    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    prefer: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return bool(self.include or self.exclude or self.prefer)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> TypeSelection:
        groups = []
        for key in ("include_types", "exclude_types", "prefer_types"):
            raw = values.get(key, [])
            if not isinstance(raw, tuple | list) or any(
                not isinstance(v, str) or not re.fullmatch(r"[\w][\w ,/-]*", v.strip())
                for v in raw
            ):
                raise ValueError(f"{key} must be a list of publication type names")
            groups.append(tuple(dict.fromkeys(normalized_type(v) for v in raw)))
        return cls(*groups)

    def to_dict(self) -> dict[str, list[str]]:
        return {
            key: list(values)
            for key, values in (
                ("include_types", self.include),
                ("exclude_types", self.exclude),
                ("prefer_types", self.prefer),
            )
            if values
        }

    def steps(self, source: str, query: str) -> list[tuple[str, str]]:
        steps = [("unfiltered", query)]
        if self.include:
            query = f"({query}) AND {_field_clause(source, self.include)}"
            steps.append(("include_types", query))
        for label in self.exclude:
            query = f"({query}) NOT {_field_clause(source, (label,))}"
            steps.append((f"exclude:{label}", query))
        return steps

    def tiers(self, source: str, filtered: str) -> tuple[str, ...]:
        if not self.prefer:
            return (filtered,)
        preferred = _field_clause(source, self.prefer)
        return f"({filtered}) AND {preferred}", f"({filtered}) NOT {preferred}"

    def counts(
        self, steps: list[tuple[str, str]], count: Callable[[str], int], final: int
    ) -> dict[str, int]:
        """Count incremental removals before the download or sample cap."""
        counts = [count(q) for _, q in steps[:-1]] + [final]
        return {
            name: counts[i - 1] - counts[i] for i, (name, _) in enumerate(steps) if i
        }

    def select[T](
        self, articles: Iterable[T], labels: Callable[[T], list[str]]
    ) -> tuple[list[T], dict[str, int]]:
        """Apply the same ordering to an explicit list of metadata records."""
        selected = [(a, {normalized_type(s) for s in labels(a)}) for a in articles]
        counts = {}
        if self.include:
            before = len(selected)
            selected = [item for item in selected if item[1].intersection(self.include)]
            counts["include_types"] = before - len(selected)
        for exclude in self.exclude:
            before = len(selected)
            selected = [item for item in selected if exclude not in item[1]]
            counts[f"exclude:{exclude}"] = before - len(selected)
        if self.prefer:
            selected.sort(key=lambda item: not item[1].intersection(self.prefer))
        return [a for a, _ in selected], counts


NO_TYPE_FILTERS = TypeSelection()


def ranked_page[T](
    tiers: tuple[str, ...],
    limit: int,
    search: Callable[[str, int], tuple[list[T], int]],
    count: Callable[[str], int],
) -> tuple[list[T], int]:
    """Select from disjoint query tiers in order while preserving the total hit count."""
    items: list[T] = []
    total = 0
    for term in tiers:
        if limit and len(items) >= limit:
            total += count(term)
        else:
            rows, total_for_term = search(term, limit - len(items) if limit else 0)
            items.extend(rows)
            total += total_for_term
    return items, total


def ordered_items[T](
    tiers: tuple[str, ...],
    limit: int | None,
    fetch: Callable[[str, int | None], Iterable[T]],
) -> list[T]:
    """Read preferred source matches first and stop at the shared cap."""
    rows: list[T] = []
    for term in tiers:
        remaining = limit - len(rows) if limit else limit
        rows.extend(fetch(term, remaining))
        if limit and len(rows) >= limit:
            break
    return rows
