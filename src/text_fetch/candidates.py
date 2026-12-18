"""Export searchable paper metadata and replay a user's exact JSONL selection."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from itertools import batched
from pathlib import Path
from typing import TYPE_CHECKING, Any
from xml.etree import ElementTree as ET

from .authors import AuthorMatcher, AuthorPaper
from .common import normalize_pmcid, staged_file
from .europepmc import (
    EuropePMCArticle,
    EuropePMCClient,
    _get_best_id,
    expand_papers,
)
from .preview import SOURCES, preprint_dates
from .publication_types import ordered_items, pubmed_labels, ranked_page, type_metadata

if TYPE_CHECKING:
    from .query import SearchConfig
    from .workspace import Workspace

SPECTER2 = "allenai/specter2_base"


@dataclass
class Candidate:
    """One JSONL row. Source and ID are the authority for an exact download."""

    source: str
    id: str
    title: str = ""
    abstract: str = ""
    pmid: str | None = None
    pmcid: str | None = None
    doi: str | None = None
    year: int | None = None
    journal: str | None = None
    publication_types: list[str] = field(default_factory=list)
    open_access: bool | None = None
    author_match: dict[str, Any] | None = None
    selected: bool = True
    expansion_depth: int = 0
    seed_links: int = 0
    score: float | None = None
    model: str | None = None
    model_revision: str | None = None


def _pubmed_candidate(record: ET.Element) -> Candidate:
    def words(element: ET.Element | None) -> str:
        return "".join(element.itertext()).strip() if element is not None else ""

    book = record.tag == "PubmedBookArticle"
    base = "BookDocument" if book else "MedlineCitation"
    article = base if book else f"{base}/Article"
    pmid = record.findtext(f"{base}/PMID") or ""
    metadata = "PubmedBookData" if book else "PubmedData"
    ids = {
        e.get("IdType"): e.text
        for e in record.findall(f"{metadata}/ArticleIdList/ArticleId")
    }
    date = f"{base}/Book/PubDate" if book else f"{article}/Journal/JournalIssue/PubDate"
    year = re.search(
        r"\b\d{4}\b",
        record.findtext(f"{date}/Year") or record.findtext(f"{date}/MedlineDate") or "",
    )
    return Candidate(
        "pmc",
        pmid,
        pmid=pmid,
        pmcid=ids.get("pmc"),
        doi=ids.get("doi"),
        title=words(record.find(f"{article}/ArticleTitle")),
        abstract="\n".join(
            words(e) for e in record.findall(f"{article}/Abstract/AbstractText")
        ),
        publication_types=pubmed_labels(record),
        journal=record.findtext(f"{article}/Journal/Title")
        or record.findtext(f"{base}/Book/BookTitle"),
        year=int(year[0]) if year else None,
    )


def _europepmc_candidate(article: EuropePMCArticle) -> Candidate:
    return Candidate(
        "europepmc",
        article.pmcid or f"{article.source}/{article.id}",
        title=article.title,
        abstract=article.abstract,
        doi=article.doi,
        pmid=article.pmid,
        pmcid=article.pmcid,
        year=article.pub_year,
        journal=article.journal or None,
        publication_types=article.publication_types,
        open_access=article.is_open_access,
    )


def _expanded_metadata(
    client: EuropePMCClient, papers: list[dict]
) -> Iterator[Candidate]:
    """Hydrate reference and citation rows with core metadata in short URL batches."""
    for group in batched(papers, 40):
        identifiers = [_get_best_id(p) for p in group]
        terms = []
        for source, identifier in identifiers:
            if source == "PMC" and identifier:
                terms.append(f"PMCID:{normalize_pmcid(identifier)}")
            elif (
                source
                and identifier
                and re.fullmatch(r"[A-Z0-9]+", source)
                and re.fullmatch(r"[\w./-]+", identifier)
            ):
                terms.append(f'(SRC:{source} AND EXT_ID:"{identifier}")')
        found: dict[tuple[str | None, str | None], EuropePMCArticle] = {}
        if terms:
            for article in client.iter_search(" OR ".join(terms), raise_on_error=True):
                found[(article.source, str(article.id))] = article
                if article.pmcid:
                    found[("PMC", article.pmcid)] = article
        for paper, key in zip(group, identifiers, strict=True):
            source, identifier = key
            match = found.get(key)
            if match is not None:
                row = _europepmc_candidate(match)
            else:
                pmcid = paper.get("pmcid") or (identifier if source == "PMC" else None)
                row = Candidate(
                    "europepmc",
                    pmcid or f"{source}/{identifier}"
                    if identifier
                    else str(paper.get("doi")),
                    title=paper.get("title") or "",
                    doi=paper.get("doi"),
                    pmid=paper.get("pmid") or (identifier if source == "MED" else None),
                    pmcid=pmcid,
                    journal=paper.get("journalAbbreviation"),
                )
            row.expansion_depth = paper["_expansion_depth"]
            row.seed_links = paper["seed_links"]
            yield row


def _match_authors(
    rows: list[Candidate],
    papers: Iterator[AuthorPaper],
    matcher: AuthorMatcher,
    workspace: Workspace | None,
    limit: int,
) -> None:
    # Discovery requests one extra record to detect truncation. Evidence from an
    # unseen record must not change a decision in the exported pool.
    from itertools import islice

    decisions = matcher.select(islice(papers, limit - 1), workspace, save=False)
    for row, decision in zip(rows[: limit - 1], decisions, strict=True):
        row.author_match = {
            k: decision[k] for k in ("id", "score", "accepted", "evidence")
        }
        row.selected = decision["accepted"]


def _europepmc_rows(
    config: SearchConfig,
    limit: int,
    matcher: AuthorMatcher | None,
    workspace: Workspace | None,
    expansion_counts: dict[str, int] | None,
    type_counts: dict[str, int] | None,
) -> Iterator[Candidate]:
    client = EuropePMCClient()
    expand = config.expand_references or config.expand_citations
    seed_limit = (
        min(limit, config.result_limit("europepmc") or limit) if expand else limit
    )
    types = config.type_selection
    steps = types.steps("europepmc", config.to_europepmc_query(filter_types=False))
    filtered = steps[-1][1]
    seeds = ordered_items(
        types.tiers("europepmc", filtered),
        seed_limit,
        lambda term, cap: client.iter_search(
            term, max_results=cap, raise_on_error=True
        ),
    )
    if type_counts is not None and len(steps) > 1:

        def count(term: str) -> int:
            return client.search(term, page_size=1, raise_on_error=True)[2]

        type_counts.update(types.counts(steps, count, count(filtered)))
    seed_rows = [_europepmc_candidate(seed) for seed in seeds]
    if matcher:
        _match_authors(
            seed_rows,
            (AuthorPaper.from_epmc(seed) for seed in seeds),
            matcher,
            workspace,
            limit,
        )
    yield from seed_rows
    accepted = [
        seed for seed, row in zip(seeds, seed_rows, strict=True) if row.selected
    ]
    if expand and len(seeds) < limit and accepted:
        result = expand_papers(
            client,
            accepted,
            config.expand_references,
            config.expand_citations,
            config.expansion_depth,
            limit - len(seeds),
            collect_seed_links=True,
            types=types,
            expansion_date_range=config.expansion_date_range,
        )
        if type_counts is not None:
            for name, removed in result.expansion_stats.get(
                "type_filters_removed", {}
            ).items():
                type_counts["expansion:" + name] = removed
        if expansion_counts is not None and config.expansion_date_range:
            for key in ("excluded_by_date", "unknown_publication_date"):
                expansion_counts[key] = result.expansion_stats.get(key, 0)
        if result.id_issues["lookup_failed"]:
            raise ValueError("Incomplete Europe PMC citation or reference lists")
        yield from _expanded_metadata(client, result.all_papers)


def _source_rows(
    source: str,
    config: SearchConfig,
    limit: int,
    email: str | None,
    api_key: str | None,
    workspace: Workspace | None,
    expansion_counts: dict[str, int] | None,
    type_counts: dict[str, int] | None,
) -> Iterator[Candidate]:
    matcher = config.author_matcher(source)
    if source == "pmc":
        from .ncbi import NCBIClient

        if not email:
            raise ValueError("PMC candidate discovery requires an NCBI email")
        with NCBIClient(email=email, api_key=api_key) as client:
            types = config.type_selection
            steps = types.steps("pmc", config.to_pubmed_query(filter_types=False))

            def count(term: str) -> int:
                return int(client.esearch(term, max_results=0)["count"])

            ids, total = ranked_page(
                types.tiers("pmc", steps[-1][1]), limit, client.search_pubmed, count
            )
            if type_counts is not None:
                type_counts.update(types.counts(steps, count, total))
            if matcher:
                records = list(client.pubmed_records(ids))
                rows = [_pubmed_candidate(record) for record in records]
                _match_authors(
                    rows,
                    (AuthorPaper.from_pubmed(record) for record in records),
                    matcher,
                    workspace,
                    limit,
                )
                yield from rows
            else:
                for record in client.pubmed_records(ids):
                    yield _pubmed_candidate(record)
    elif source == "europepmc":
        yield from _europepmc_rows(
            config, limit, matcher, workspace, expansion_counts, type_counts
        )
    elif source == "arxiv":
        from .arxiv import ArxivClient

        for a in ArxivClient().search(
            config.to_arxiv_query(), limit, strict_records=True
        ):
            yield Candidate(
                source,
                a.arxiv_id,
                a.title,
                a.abstract,
                doi=a.doi,
                year=a.published.year,
                publication_types=["Preprint"],
                open_access=True,
            )
    elif source in ("biorxiv", "medrxiv"):
        from .biorxiv import BiorxivClient

        server = BiorxivClient(server="biorxiv" if source == "biorxiv" else "medrxiv")
        params = config.to_biorxiv_params(source)
        start, end = params.get("start_date"), params.get("end_date")
        if query := params.get("search_query"):
            preprints = server.search_europepmc(
                query, start, end, params.get("category"), limit
            )
        else:
            start, end = preprint_dates(start, end, None)
            preprints = server.search(
                start, end, params.get("category"), max_results=limit
            )
        for preprint in preprints:
            yield Candidate(
                source,
                preprint.doi,
                preprint.title,
                preprint.abstract,
                doi=preprint.doi,
                year=preprint.date.year,
                publication_types=["Preprint"],
                open_access=True,
            )
    elif source == "chemrxiv":
        from .chemrxiv import ChemrxivClient

        params = {**config.to_chemrxiv_params(), "max_results": limit}
        for work in ChemrxivClient().iter_search(**params):
            yield Candidate(
                source,
                work.item_id,
                work.title,
                work.abstract,
                doi=work.doi,
                year=work.published_date.year,
                publication_types=["Preprint"],
                open_access=True,
            )
    elif source == "osti":
        from .osti import OstiClient

        params = {**config.to_osti_params(), "max_results": limit}
        rows = []
        people = {}
        for item in OstiClient().iter_search(**params):
            if matcher:
                people[item.osti_id] = AuthorPaper.from_osti(item)
            rows.append(
                Candidate(
                    source,
                    item.osti_id,
                    item.title,
                    item.abstract,
                    doi=item.doi,
                    year=int(item.publication_date[:4])
                    if item.publication_date
                    else None,
                    publication_types=[item.product_type] if item.product_type else [],
                    journal=item.journal_name,
                    open_access=True if item.fulltext_url else None,
                )
            )
        if matcher:
            # A record excluded by type or beyond the inspection cap cannot
            # provide evidence for an author decision on eligible records.
            eligible, _ = config.type_selection.select(
                rows[: limit - 1], lambda row: row.publication_types
            )
            _match_authors(
                eligible, (people[r.id] for r in eligible), matcher, workspace, limit
            )
        yield from rows
    else:
        raise ValueError(f"Unknown candidate source: {source}")


def discover(
    config: SearchConfig,
    limit: int,
    email: str | None,
    api_key: str | None,
    workspace: Workspace | None = None,
    *,
    expansion_counts: dict[str, int] | None = None,
    type_counts: dict[str, dict[str, int]] | None = None,
) -> tuple[list[Candidate], list[str]]:
    """Enumerate up to limit source records per source, independently of download budgets."""
    rows = []
    capped = []
    for source in dict.fromkeys(config.sources or ["pmc"]):
        seen = set()
        inspected: list[Candidate] = []
        removed: dict[str, int] = {}
        for n, row in enumerate(
            _source_rows(
                source,
                config,
                limit + 1,
                email,
                api_key,
                workspace,
                expansion_counts,
                removed if type_counts is not None else None,
            )
        ):
            if n == limit:
                capped.append(source)
                break
            if row.id not in seen:
                inspected.append(row)
                seen.add(row.id)
        if source not in ("pmc", "europepmc") and config.type_selection:
            inspected, removed = config.type_selection.select(
                inspected, lambda row: row.publication_types
            )
        if type_counts is not None and removed:
            type_counts[source] = removed
        rows.extend(inspected)
    return rows, capped


def rank_candidates(rows: list[Candidate], topic: str) -> None:
    """Order rows by cosine similarity using locally cached SPECTER2 weights."""
    if not topic.strip():
        raise ValueError("--rank-by requires a nonempty topic")
    if not rows:
        return
    for row, (score, revision) in zip(rows, _specter_scores(rows, topic), strict=True):
        row.score, row.model, row.model_revision = score, SPECTER2, revision
    rows.sort(key=lambda r: (r.score if r.score is not None else -1.0), reverse=True)


def _specter_scores(
    rows: list[Candidate], topic: str
) -> Iterator[tuple[float, str | None]]:
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise ValueError("Topic ranking requires chatty-text-fetch[rank]") from exc
    try:
        tok = AutoTokenizer.from_pretrained(SPECTER2, local_files_only=True)
        model = AutoModel.from_pretrained(SPECTER2, local_files_only=True).eval()
    except OSError as exc:
        raise ValueError(
            f"Cache {SPECTER2} before ranking (hf download {SPECTER2})"
        ) from exc

    def encode(texts: list[str]) -> Any:
        tokens = tok(
            texts, padding=True, truncation=True, max_length=512, return_tensors="pt"
        )
        return torch.nn.functional.normalize(
            model(**tokens).last_hidden_state[:, 0], dim=1
        )

    with torch.inference_mode():
        query = encode([topic])[0]
        for batch in batched(rows, 8):
            embeddings = encode(
                [f"{r.title} {tok.sep_token} {r.abstract}" for r in batch]
            )
            for score in (embeddings @ query).tolist():
                yield score, getattr(model.config, "_commit_hash", None)


def apply_budgets(rows: list[Candidate], config: SearchConfig) -> None:
    """Mark the highest-ranked matches within each configured download budget."""
    taken: dict[tuple[str, bool], int] = defaultdict(int)
    for row in rows:
        if row.author_match and not row.author_match["accepted"]:
            row.selected = False
            continue
        expanded = bool(row.expansion_depth)
        budget = config.max_expansion if expanded else config.result_limit(row.source)
        group = row.source, expanded
        row.selected = not budget or taken[group] < budget
        taken[group] += 1


def write_candidates(path: Path, rows: list[Candidate]) -> None:
    """Publish a complete UTF-8 JSONL file only after every row was serialized."""
    with staged_file(path) as staged, staged.open("w", encoding="utf-8") as output:
        for row in rows:
            metadata = type_metadata({row.source: row.publication_types})
            output.write(
                json.dumps(
                    {
                        **asdict(row),
                        "normalized_types": metadata["publication_types"],
                        "retracted": metadata["retracted"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def read_candidates(path: Path) -> tuple[list[Candidate], str]:
    """Read JSONL in order and digest the same bytes used to make the selection."""
    rows = []
    seen = set()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for number, raw in enumerate(stream, 1):
            digest.update(raw)
            if not raw.strip():
                continue
            try:
                obj = json.loads(raw)
                if not isinstance(obj, dict) or obj.get("source") not in SOURCES:
                    raise ValueError("expected a supported source")
                if not isinstance(obj.get("id"), str) or not obj["id"].strip():
                    raise ValueError("expected a nonempty string ID")
                row = Candidate(
                    **{
                        k: v
                        for k, v in obj.items()
                        if k in Candidate.__dataclass_fields__
                    }
                )
                if not isinstance(row.title, str) or not isinstance(row.abstract, str):
                    raise ValueError("expected text for title and abstract")
                if (
                    not isinstance(row.seed_links, int)
                    or isinstance(row.seed_links, bool)
                    or row.seed_links < 0
                ):
                    raise ValueError("expected a nonnegative seed_links count")
                if not isinstance(row.publication_types, list) or any(
                    not isinstance(label, str) for label in row.publication_types
                ):
                    raise ValueError("expected a list of publication type names")
                if not isinstance(row.selected, bool):
                    raise ValueError("expected a boolean selected flag")
                key = (row.source, row.id)
                if key not in seen:
                    rows.append(row)
                    seen.add(key)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}, line {number}: {exc}") from exc
    return rows, digest.hexdigest()


def selected_ids(
    rows: list[Candidate], *, workspace: bool = False
) -> dict[str, list[str]]:
    """Validate the entire selection before creating output or downloading."""
    from .chemrxiv import ChemrxivClient
    from .osti import OstiClient

    groups: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        value = row.id
        if row.source == "europepmc":
            try:
                value = normalize_pmcid(value)
            except ValueError as exc:
                raise ValueError(
                    f"Europe PMC candidate {value!r} has no downloadable PMCID"
                ) from exc
        elif row.source == "pmc":
            if not re.fullmatch(r"[0-9]+", value):
                raise ValueError(f"Invalid PubMed ID {value!r}")
        elif row.source == "arxiv":
            if not re.fullmatch(
                r"(?:[0-9]{4}\.[0-9]{4,5}|[A-Za-z][A-Za-z.-]*/[0-9]{7})(?:v[1-9][0-9]*)?",
                value,
            ):
                raise ValueError(f"Invalid arXiv ID {value!r}")
        elif row.source in ("biorxiv", "medrxiv"):
            if not re.fullmatch(r"10\.[0-9]{4,9}/[-._;()/:A-Za-z0-9]+", value) or any(
                part in ("", ".", "..") for part in value.split("/")
            ):
                raise ValueError(f"Invalid {row.source} DOI {value!r}")
            value = value.lower()
        elif row.source == "osti":
            value = OstiClient.normalize_id(value)
        elif row.source == "chemrxiv":
            value = ChemrxivClient.normalize_id(value)
        else:
            raise ValueError(f"Unknown candidate source: {row.source}")
        groups[row.source].append(value)
    versions: dict[str, str] = {}
    for identifier in groups.get("arxiv", []):
        base = re.sub(r"v[0-9]+$", "", identifier)
        other = versions.setdefault(base, identifier)
        if other != identifier and (workspace or identifier == base or other == base):
            reason = (
                "a workspace deduplicates by DOI"
                if workspace
                else "an unversioned ID may refer to the same version"
            )
            raise ValueError(f"Choose one arXiv version for {base}: {reason}")
    return {source: list(dict.fromkeys(ids)) for source, ids in groups.items()}


def fetch_selection(
    groups: dict[str, list[str]],
    output_dir: Path,
    workspace: Workspace | None,
    email: str | None,
    api_key: str | None,
    grobid_url: str | None,
    resume: bool,
) -> dict[str, dict[str, Any]]:
    """Run existing source downloaders in explicit-ID mode; an empty file does no work."""
    from .arxiv import fetch_arxiv
    from .biorxiv import fetch_biorxiv, fetch_medrxiv
    from .chemrxiv import fetch_chemrxiv
    from .europepmc import fetch_europepmc
    from .ncbi import NCBIError
    from .osti import fetch_osti
    from .pmc import fetch_pmc

    results = {}
    for source, ids in groups.items():
        opts: dict[str, Any] = dict(
            output_dir=output_dir / source,
            workspace=workspace,
            resume=resume,
            max_results=len(ids),
        )
        try:
            if source == "pmc":
                stats = fetch_pmc(pmids=ids, email=email or "", api_key=api_key, **opts)
            elif source == "europepmc":
                stats = fetch_europepmc(
                    pmcids=ids, email=email, api_key=api_key, **opts
                )
            elif source == "arxiv":
                stats = fetch_arxiv(arxiv_ids=ids, grobid_url=grobid_url, **opts)
            elif source == "osti":
                stats = fetch_osti(osti_ids=ids, grobid_url=grobid_url, **opts)
            elif source == "chemrxiv":
                stats = fetch_chemrxiv(item_ids=ids, grobid_url=grobid_url, **opts)
            else:
                fetch_preprints = (
                    fetch_biorxiv if source == "biorxiv" else fetch_medrxiv
                )
                stats = fetch_preprints(dois=ids, grobid_url=grobid_url, **opts)
        except (OSError, RuntimeError, ValueError, NCBIError, ET.ParseError) as exc:
            stats = {"errors": 1, "error": str(exc)}
        # Surface missing explicit records even when a source treats unavailable
        # full text or a failed metadata lookup as a skip.
        available = stats.get("pmcids_available", stats.get("articles_found", 0))
        stats["missing"] = max(0, len(ids) - available)
        results[source] = stats
    return results
