"""JSON config → multi-source query builder.

Provides SearchConfig dataclass for loading JSON search configurations
and converting them to queries for various sources (PubMed, Europe PMC,
arXiv, bioRxiv, ChemRxiv, OSTI.GOV).
"""

from __future__ import annotations

__all__ = [
    "ALL_SOURCES",
    "SearchConfig",
    "SearchConfigError",
    "SourceName",
    "SourceOptions",
]

import json
import logging
import re
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Literal

from .authors import AuthorMatcher, AuthorPolicy, normalize_orcid
from .publication_types import TypeSelection

logger = logging.getLogger(__name__)

# Type alias for supported source names
SourceName = Literal[
    "pmc", "europepmc", "arxiv", "biorxiv", "medrxiv", "chemrxiv", "osti"
]

ALL_SOURCES: list[SourceName] = [
    "pmc",
    "europepmc",
    "arxiv",
    "biorxiv",
    "medrxiv",
    "chemrxiv",
    "osti",
]


class SearchConfigError(Exception):
    """Error in search configuration."""

    pass


def _result_limit(value: Any, field_name: str) -> int:
    if value is None:
        return 0
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise SearchConfigError(f"{field_name} must be a nonnegative integer")
    return value


def _optional_text(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise SearchConfigError(f"{field_name} must be a nonempty string")
    return value


def _flag(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise SearchConfigError(f"{field_name} must be true or false")
    return value


def _expansion_depth(value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise SearchConfigError("expansion_depth must be a positive integer")
    return value


def _max_expansion(value: Any) -> int | None:
    """None, or a positive cap; 0 means unlimited, like None."""
    return _result_limit(value, "max_expansion") or None


@dataclass
class SourceOptions:
    """Source-specific options for multi-source queries."""

    # arXiv/biorxiv/medrxiv/chemrxiv categories; OSTI product types
    categories: list[str] = field(default_factory=list)

    # Extra query terms for this source only
    extra_keywords: list[str] = field(default_factory=list)

    # Override max_results for this source
    max_results: int | None = None

    # Author for this source only. OSTI needs "Last, First", not the
    # "hlavacek ws" form PubMed and Europe PMC use.
    author: str | None = None

    keep_pdfs: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SourceOptions:
        """Create SourceOptions from dictionary."""
        return cls(
            categories=data.get("categories", []),
            keep_pdfs=_flag(data.get("keep_pdfs", False), "keep_pdfs"),
            extra_keywords=data.get("extra_keywords", []),
            max_results=(
                _result_limit(data["max_results"], "max_results")
                if data.get("max_results") is not None
                else None
            ),
            author=_optional_text(data.get("author"), "author"),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        result: dict[str, Any] = {}
        if self.keep_pdfs:
            result["keep_pdfs"] = True
        if self.categories:
            result["categories"] = self.categories
        if self.extra_keywords:
            result["extra_keywords"] = self.extra_keywords
        if self.max_results is not None:
            result["max_results"] = self.max_results
        if self.author:
            result["author"] = self.author
        return result


@dataclass
class DateRange:
    """Inclusive dates in the search config's YYYY/MM/DD notation."""

    start: str = ""
    end: str = ""

    def validate(self) -> list[str]:
        errors = []
        for name, value in (("start", self.start), ("end", self.end)):
            if value == "":
                continue
            try:
                if not isinstance(value, str) or not re.fullmatch(
                    r"[0-9]{4}/[0-9]{2}/[0-9]{2}", value
                ):
                    raise ValueError
                date.fromisoformat(value.replace("/", "-"))
            except ValueError:
                errors.append(f"Invalid {name} date: {value!r} (expected YYYY/MM/DD)")
        if not errors and self.start and self.end and self.start > self.end:
            errors.append("The start date is later than the end date")
        if not self.start and not self.end:
            errors.append("Specify a start date or end date")
        return errors

    @classmethod
    def from_dict(cls, value: Any, name: str) -> DateRange | None:
        if value is None:
            return None
        if not isinstance(value, dict) or set(value) - {"start", "end"}:
            raise SearchConfigError(f"{name} must be an object with start or end dates")
        bounds = {
            key: bound.replace("-", "/")
            if isinstance(bound, str)
            and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", bound)
            else bound
            for key, bound in value.items()
        }
        dates = cls(**bounds)
        if errors := dates.validate():
            raise SearchConfigError(f"{name}: {', '.join(errors)}")
        return dates

    def to_dict(self) -> dict[str, str]:
        return {k: v for k, v in (("start", self.start), ("end", self.end)) if v}

    def to_pubmed_filter(self) -> str:
        return f"{self.start or '1000/01/01'}:{self.end or '3000/12/31'}[dp]"

    def to_arxiv_filter(self) -> str:
        start = (self.start or "1000/01/01").replace("/", "")
        end = (self.end or "3000/12/31").replace("/", "")
        return f"submittedDate:[{start}0000 TO {end}2359]"


@dataclass
class SearchConfig:
    """Search configuration for multi-source queries.

    Supports multiple configuration formats:
    1. Simple author/keyword search:
       {"author": "hlavacek ws", "keywords": ["systems biology"]}

    2. Complex multi-category search (ebola.json format):
       {"virus_keywords": [...], "disease_keywords": [...], ...}

    3. Multi-source unified search:
       {"author": "hlavacek ws", "sources": ["pmc", "europepmc"]}

    Example:
        >>> config = SearchConfig.from_json("input/search.json")
        >>> query = config.to_pubmed_query()
        >>> print(query)
        'hlavacek ws[au] AND (systems biology[tiab] OR modeling[tiab])'
    """

    # Metadata
    name: str | None = None
    description: str | None = None

    # Basic fields
    author: str | None = None
    keywords: list[str] = field(default_factory=list)

    # Extended keyword categories (ebola.json format)
    virus_keywords: list[str] = field(default_factory=list)
    disease_keywords: list[str] = field(default_factory=list)
    vaccine_keywords: list[str] = field(default_factory=list)

    # Date filtering
    date_range: DateRange | None = None

    # arXiv-specific fields
    arxiv_categories: list[str] = field(default_factory=list)

    # Multi-source support
    sources: list[str] = field(default_factory=list)
    source_options: dict[str, SourceOptions] = field(default_factory=dict)
    max_results_per_source: int = 0  # Unlimited
    open_access_only: bool = True
    deduplicate_by_doi: bool = True

    # Expansion configuration (europepmc only); max_expansion None means
    # unlimited
    expand_references: bool = False
    expand_citations: bool = False
    expansion_depth: int = 1
    max_expansion: int | None = None

    # Source file path (for error messages)
    source_path: str | None = None

    # Additional groups of alternative terms, combined with AND across groups.
    keyword_groups: list[list[str]] | dict[str, list[str]] = field(default_factory=list)

    include_types: list[str] = field(default_factory=list)
    exclude_types: list[str] = field(default_factory=list)
    prefer_types: list[str] = field(default_factory=list)

    expansion_date_range: DateRange | None = None

    orcid: str | None = None
    author_disambiguation: AuthorPolicy | None = None

    def author_matcher(self, source: str) -> AuthorMatcher | None:
        """Return a matcher only where source metadata supports identity evidence."""
        if self.author_disambiguation is None:
            if self.orcid and source not in {"pmc", "europepmc"}:
                raise SearchConfigError(f"ORCID search is unavailable for {source}")
            return None
        if source not in {"pmc", "europepmc", "osti"}:
            raise SearchConfigError(
                f"Author disambiguation is unavailable for {source}"
            )
        name = self.author
        if source == "osti":
            name = self.source_options.get(source, SourceOptions()).author or name
        if not name or not isinstance(name, str) or not name.strip():
            raise SearchConfigError("author_disambiguation requires an author name")
        return AuthorMatcher(
            name,
            normalize_orcid(self.orcid) if self.orcid else None,
            self.author_disambiguation,
            source,
        )

    @property
    def type_selection(self) -> TypeSelection:
        """Publication-type filters and preferences used by metadata searches."""
        return TypeSelection.from_dict(vars(self))

    @classmethod
    def from_json(cls, path: str | Path) -> SearchConfig:
        """Load and validate config from JSON file.

        Args:
            path: Path to JSON configuration file.

        Returns:
            SearchConfig instance.

        Raises:
            SearchConfigError: If file cannot be read or parsed.
        """
        path = Path(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as e:
            raise SearchConfigError(f"Config file not found: {path}") from e
        except json.JSONDecodeError as e:
            raise SearchConfigError(f"Invalid JSON in {path}: {e}") from e

        return cls.from_dict(data, source_path=str(path))

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], source_path: str | None = None
    ) -> SearchConfig:
        """Create SearchConfig from dictionary.

        Args:
            data: Configuration dictionary.
            source_path: Optional source file path.

        Returns:
            SearchConfig instance.
        """
        date_range = DateRange.from_dict(data.get("date_range"), "date_range")
        expansion_dates = DateRange.from_dict(
            data.get("expansion_date_range"), "expansion_date_range"
        )

        # Parse source_options
        source_options: dict[str, SourceOptions] = {}
        if "source_options" in data:
            for source, opts in data["source_options"].items():
                source_options[source] = SourceOptions.from_dict(opts)

        keyword_groups = data.get("keyword_groups", [])
        groups = (
            list(keyword_groups.values())
            if isinstance(keyword_groups, dict)
            else keyword_groups
        )
        if not isinstance(groups, list) or any(
            not isinstance(group, list)
            or not group
            or not all(isinstance(term, str) and term.strip() for term in group)
            for group in groups
        ):
            raise SearchConfigError(
                "keyword_groups must contain groups of nonempty keyword strings"
            )

        try:
            selection = TypeSelection.from_dict(data)
            orcid = normalize_orcid(data["orcid"]) if "orcid" in data else None
            policy = (
                AuthorPolicy.parse(data["author_disambiguation"])
                if "author_disambiguation" in data
                else None
            )
        except ValueError as exc:
            raise SearchConfigError(str(exc)) from exc

        return cls(
            **selection.to_dict(),
            orcid=orcid,
            author_disambiguation=policy,
            name=data.get("name"),
            description=data.get("description"),
            author=data.get("author"),
            keywords=data.get("keywords", []),
            keyword_groups=keyword_groups,
            virus_keywords=data.get("virus_keywords", []),
            disease_keywords=data.get("disease_keywords", []),
            vaccine_keywords=data.get("vaccine_keywords", []),
            date_range=date_range,
            expansion_date_range=expansion_dates,
            arxiv_categories=data.get("arxiv_categories", []),
            sources=data.get("sources", []),
            source_options=source_options,
            max_results_per_source=_result_limit(
                data.get("max_results_per_source", 0), "max_results_per_source"
            ),
            open_access_only=data.get("open_access_only", True),
            deduplicate_by_doi=data.get("deduplicate_by_doi", True),
            expand_references=_flag(
                data.get("expand_references", False), "expand_references"
            ),
            expand_citations=_flag(
                data.get("expand_citations", False), "expand_citations"
            ),
            expansion_depth=_expansion_depth(data.get("expansion_depth", 1)),
            max_expansion=_max_expansion(data.get("max_expansion")),
            source_path=source_path,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        result: dict[str, Any] = dict(self.type_selection.to_dict())
        if self.orcid:
            result["orcid"] = self.orcid
        if self.author_disambiguation is not None:
            result["author_disambiguation"] = asdict(self.author_disambiguation)
        if self.name:
            result["name"] = self.name
        if self.description:
            result["description"] = self.description
        if self.author:
            result["author"] = self.author
        if self.keywords:
            result["keywords"] = self.keywords
        if self.keyword_groups:
            result["keyword_groups"] = self.keyword_groups
        if self.virus_keywords:
            result["virus_keywords"] = self.virus_keywords
        if self.disease_keywords:
            result["disease_keywords"] = self.disease_keywords
        if self.vaccine_keywords:
            result["vaccine_keywords"] = self.vaccine_keywords
        if self.date_range:
            result["date_range"] = self.date_range.to_dict()
        if self.expansion_date_range:
            result["expansion_date_range"] = self.expansion_date_range.to_dict()
        if self.arxiv_categories:
            result["arxiv_categories"] = self.arxiv_categories
        if self.sources:
            result["sources"] = self.sources
        if self.source_options:
            result["source_options"] = {
                k: v.to_dict() for k, v in self.source_options.items()
            }
        # Only include if non-default values
        if self.max_results_per_source:
            result["max_results_per_source"] = self.max_results_per_source
        if not self.open_access_only:
            result["open_access_only"] = self.open_access_only
        if not self.deduplicate_by_doi:
            result["deduplicate_by_doi"] = self.deduplicate_by_doi
        # Expansion configuration (only include if non-default)
        if self.expand_references:
            result["expand_references"] = self.expand_references
        if self.expand_citations:
            result["expand_citations"] = self.expand_citations
        if self.expansion_depth != 1:
            result["expansion_depth"] = self.expansion_depth
        if self.max_expansion is not None:
            result["max_expansion"] = self.max_expansion
        return result

    @property
    def _all_keyword_groups(self) -> list[list[str]]:
        groups = self.keyword_groups
        extra = groups.values() if isinstance(groups, dict) else groups
        return [
            self.keywords,
            self.virus_keywords,
            self.disease_keywords,
            self.vaccine_keywords,
            *extra,
        ]

    @property
    def all_keywords(self) -> list[str]:
        """Combine all keyword arrays.

        Returns:
            List of all keywords from all categories.
        """
        return [term for group in self._all_keyword_groups for term in group]

    def validate(self) -> list[str]:
        """Validate configuration.

        Returns:
            List of validation errors (empty if valid).
        """
        errors = []

        # Must have at least one search criterion
        has_author = bool(self.author)
        has_keywords = bool(self.all_keywords)

        if not (has_author or has_keywords or self.orcid or self.date_range):
            errors.append(
                "Config must specify at least one of: author, keywords, keyword_groups, "
                "virus_keywords, disease_keywords, vaccine_keywords"
            )

        # Validate date range if present
        if self.date_range:
            errors.extend(self.date_range.validate())

        return errors

    def _pubmed_author_terms(self) -> list[str]:
        terms = [f"{self.author}[au]"] if self.author else []
        if self.orcid:
            clause = f'"{normalize_orcid(self.orcid)}"[auid]'
            if self.author_disambiguation and terms:
                return [f"({terms[0]} OR {clause})"]
            terms.append(clause)
        return terms

    def to_pubmed_query(self, *, filter_types: bool = True) -> str:
        """Convert config to PubMed query syntax.

        Returns:
            PubMed query string.

        Raises:
            SearchConfigError: If config is invalid.

        Example:
            >>> config = SearchConfig(author="hlavacek ws")
            >>> config.to_pubmed_query()
            'hlavacek ws[au]'
        """
        errors = self.validate()
        if errors:
            raise SearchConfigError(f"Invalid config: {'; '.join(errors)}")

        parts = self._pubmed_author_terms()

        # Keyword searches (combine all keyword categories with OR)
        all_kw = self.all_keywords
        if all_kw:
            # Each keyword searches title/abstract
            kw_parts = [f'"{kw}"[tiab]' for kw in all_kw]
            if len(kw_parts) == 1:
                parts.append(kw_parts[0])
            else:
                parts.append(f"({' OR '.join(kw_parts)})")

        # Date range filter
        if self.date_range:
            parts.append(self.date_range.to_pubmed_filter())

        query = " AND ".join(parts)
        return self.type_selection.steps("pmc", query)[-1][1] if filter_types else query

    def to_pubmed_query_by_category(self, *, filter_types: bool = True) -> str:
        """Convert config to PubMed query with category grouping.

        This variant groups keywords by category with AND between categories.
        Useful for multi-category searches like ebola.json.

        Returns:
            PubMed query string.

        Example:
            For ebola.json, produces:
            (virus_kw1 OR virus_kw2)[tiab] AND
            (disease_kw1 OR disease_kw2)[tiab] AND
            (vaccine_kw1 OR vaccine_kw2)[tiab] AND
            date_range[dp]
        """
        errors = self.validate()
        if errors:
            raise SearchConfigError(f"Invalid config: {'; '.join(errors)}")

        parts = self._pubmed_author_terms()

        # Group keywords by category
        for cat_keywords in self._all_keyword_groups:
            if cat_keywords:
                kw_parts = [f'"{kw}"[tiab]' for kw in cat_keywords]
                if len(kw_parts) == 1:
                    parts.append(kw_parts[0])
                else:
                    parts.append(f"({' OR '.join(kw_parts)})")

        # Date range filter
        if self.date_range:
            parts.append(self.date_range.to_pubmed_filter())

        query = " AND ".join(parts)
        return self.type_selection.steps("pmc", query)[-1][1] if filter_types else query

    def to_arxiv_query(self) -> str:
        """Convert config to arXiv query syntax.

        Returns:
            arXiv query string.

        Raises:
            SearchConfigError: If config has no searchable criteria.

        Example:
            >>> config = SearchConfig(author="hlavacek ws")
            >>> config.to_arxiv_query()
            'au:"hlavacek ws"'
        """
        from .arxiv import build_query

        # Check we have something to search
        has_author = bool(self.author)
        has_keywords = bool(self.all_keywords)
        has_categories = bool(self.arxiv_categories)

        if (
            not has_author
            and not has_keywords
            and not has_categories
            and not self.date_range
        ):
            raise SearchConfigError(
                "Config must specify at least one of: author, keywords, "
                "or arxiv_categories for arXiv search"
            )

        query = build_query(
            author=self.author,
            all_keywords=self.all_keywords if self.all_keywords else None,
            categories=self.arxiv_categories if self.arxiv_categories else None,
        )
        if self.date_range:
            if errors := self.date_range.validate():
                raise SearchConfigError(", ".join(errors))
            clause = self.date_range.to_arxiv_filter()
            return f"({query}) AND {clause}" if query else clause
        return query

    def _europepmc_terms(
        self,
        keyword_field: str = "",
        extra_keywords: list[str] | None = None,
        *,
        author: bool = True,
    ) -> list[str]:
        """Combine quoted author and keyword clauses, with OR within each group."""

        def quote(value: str) -> str:
            escaped = value.replace("\\", "\\\\").replace('"', '\\"')
            return f'"{escaped}"'

        parts = [f"AUTH:{quote(self.author)}"] if self.author and author else []
        for group in (*self._all_keyword_groups, extra_keywords):
            if group:
                terms = [f"{keyword_field}{quote(kw)}" for kw in group]
                parts.append(terms[0] if len(terms) == 1 else f"({' OR '.join(terms)})")
        return parts

    def to_europepmc_query(self, *, filter_types: bool = True) -> str:
        """Convert config to Europe PMC Lucene query syntax.

        For multi-category searches (virus_keywords, disease_keywords, etc.),
        groups keywords by category with AND between categories:
        (virus_kw1 OR virus_kw2) AND (disease_kw1 OR ...) AND ...

        Returns:
            Europe PMC query string.

        Example:
            >>> config = SearchConfig(
            ...     author="hlavacek ws", keywords=["modeling"]
            ... )
            >>> config.to_europepmc_query()
            'AUTH:"hlavacek ws" AND "modeling" AND OPEN_ACCESS:Y AND HAS_FT:Y'
        """
        parts = self._europepmc_terms()
        if self.orcid:
            clause = f'AUTHORID:"{normalize_orcid(self.orcid)}"'
            if self.author_disambiguation and self.author:
                parts[0] = f"({parts[0]} OR {clause})"
            else:
                parts.append(clause)

        # Date range
        if self.date_range:
            start = self._date_iso("start")
            end = self._date_iso("end")
            if start or end:
                start = start or "*"
                end = end or "*"
                parts.append(f"FIRST_PDATE:[{start} TO {end}]")

        # Open access filter
        if self.open_access_only:
            parts.append("OPEN_ACCESS:Y")

        # Full text required
        parts.append("HAS_FT:Y")

        query = " AND ".join(parts) if parts else "*"
        return (
            self.type_selection.steps("europepmc", query)[-1][1]
            if filter_types
            else query
        )

    def result_limit(self, source: str) -> int:
        """Return the search limit for this source, with zero meaning unlimited."""
        opts = self.source_options.get(source)
        if opts is not None and opts.max_results is not None:
            return opts.max_results
        return self.max_results_per_source

    def to_biorxiv_params(self, server: str = "biorxiv") -> dict[str, Any]:
        """Convert config to bioRxiv/medRxiv fetch parameters.

        Args:
            server: Either "biorxiv" or "medrxiv".

        Returns:
            Dictionary of parameters for fetch_biorxiv/fetch_medrxiv.
        """
        params: dict[str, Any] = {
            "max_results": self.result_limit(server),
        }

        # Get source-specific options
        opts = self.source_options.get(server, SourceOptions())
        terms = self._europepmc_terms("TITLE_ABS:", opts.extra_keywords)
        if terms:
            params["search_query"] = " AND ".join(terms)
        if opts.categories:
            # bioRxiv uses single category
            params["category"] = opts.categories[0]

        # Convert date range
        if self.date_range:
            params["start_date"] = self._date_iso("start")
            params["end_date"] = self._date_iso("end")

        return params

    def to_chemrxiv_params(self) -> dict[str, Any]:
        """Convert config to ChemRxiv fetch parameters.

        Returns:
            Dictionary of parameters for fetch_chemrxiv.
        """
        params: dict[str, Any] = {
            "max_results": self.result_limit("chemrxiv"),
        }

        opts = self.source_options.get("chemrxiv", SourceOptions())
        terms = [*self.all_keywords, *opts.extra_keywords]
        if self.author:
            terms.append(self.author)
        if terms:
            params["term"] = " ".join(terms)

        if opts.categories:
            from .chemrxiv import ChemrxivClient

            raise ValueError(ChemrxivClient.CATEGORY_ERROR)

        # Convert date range
        if self.date_range:
            params["date_from"] = self._date_iso("start")
            params["date_to"] = self._date_iso("end")

        return params

    def to_osti_params(self) -> dict[str, Any]:
        """Convert config to OSTI.GOV fetch parameters.

        Keyword groups become a query with OR within each group and AND
        across groups. The author is searched in OSTI's author field; OSTI
        needs it written "Last, First", so ``source_options.osti.author``
        can replace a PubMed-style ``author`` for this source. The source's
        categories are OSTI product types, such as "Technical Report".

        Returns:
            Dictionary of parameters for fetch_osti.
        """
        params: dict[str, Any] = {"max_results": self.result_limit("osti")}
        opts = self.source_options.get("osti", SourceOptions())
        terms = self._europepmc_terms("", opts.extra_keywords, author=False)
        if terms:
            params["query"] = " AND ".join(terms)
        author = opts.author or self.author
        if author:
            params["author"] = author
        if opts.categories:
            params["product_types"] = list(opts.categories)
        if self.date_range:
            params["date_from"] = self._date_iso("start")
            params["date_to"] = self._date_iso("end")
        return params

    def _date_iso(self, which: str) -> str | None:
        """Get date in ISO format (YYYY-MM-DD).

        Args:
            which: Either "start" or "end".

        Returns:
            Date string in YYYY-MM-DD format, or None if no date_range.
        """
        if not self.date_range:
            return None
        date_str = self.date_range.start if which == "start" else self.date_range.end
        # Convert YYYY/MM/DD to YYYY-MM-DD if needed
        return date_str.replace("/", "-") or None

    def __str__(self) -> str:
        """Return human-readable description."""
        desc_parts = []
        if self.name:
            desc_parts.append(f"name='{self.name}'")
        if self.author:
            desc_parts.append(f"author='{self.author}'")
        kw_count = len(self.all_keywords)
        if kw_count:
            desc_parts.append(f"keywords={kw_count}")
        if self.date_range:
            start = self.date_range.start
            end = self.date_range.end
            desc_parts.append(f"dates={start} to {end}")
        if self.arxiv_categories:
            desc_parts.append(f"arxiv_cats={len(self.arxiv_categories)}")
        if self.sources:
            desc_parts.append(f"sources={self.sources}")
        return f"SearchConfig({', '.join(desc_parts)})"
