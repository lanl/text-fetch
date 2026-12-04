"""Preview a search without downloading anything.

Each preview asks a source for the first page of a search, which reports
how many papers match, and returns the counts with a few sample papers.
A preview reads search metadata only: it saves no files, writes no
checkpoint and changes no workspace.

Every preview returns a dict with the same keys:

- ``source``: the source name.
- ``query``: the search as sent to the source (a string, or a dict of
  search parameters), or None for a list of IDs.
- ``matched``: how many papers the source says match, or None if it
  doesn't say.
- ``matched_is_estimate``: True when ``matched`` counts candidates that
  the fetch filters further.
- ``max_results``: the cap on the search, or None for no cap.
- ``selected``: how many matches the fetch takes, at most ``max_results``.
  Papers without downloadable full text are skipped, so a fetch saves at
  most this many.
- ``truncated``: whether the cap leaves out matches.
- ``samples``: up to ``sample_size`` papers, each with ``id``, ``title``,
  ``doi``, ``pmcid``, ``pmid`` and ``date`` (None when unknown).
- ``notes``: remarks about the counts, as sentences.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any

from .publication_types import (
    NO_TYPE_FILTERS,
    TypeSelection,
    ordered_items,
    ranked_page,
    type_metadata,
)

if TYPE_CHECKING:
    from .authors import AuthorMatcher
    from .query import SearchConfig
    from .workspace import Workspace

SAMPLE_SIZE = 10

SOURCES = ("pmc", "europepmc", "biorxiv", "medrxiv", "arxiv", "chemrxiv", "osti")


def sample(
    id: str,
    *,
    title: str | None = None,
    doi: str | None = None,
    pmcid: str | None = None,
    pmid: str | None = None,
    date: Any = None,
) -> dict[str, str | None]:
    """A sample paper, with every key present."""
    if isinstance(date, datetime):
        date = date.date().isoformat()
    return {
        "id": id,
        "title": title or None,
        "doi": doi or None,
        "pmcid": pmcid or None,
        "pmid": pmid or None,
        "date": str(date) if date else None,
    }


def _preview(
    source: str,
    query: Any,
    matched: int | None,
    max_results: int | None,
    samples: list[dict[str, Any]],
    *,
    estimate: bool = False,
    window: int | None = None,
    notes: list[str] | None = None,
) -> dict[str, Any]:
    cap = max_results or None
    reachable = matched
    if matched is not None and window is not None and matched > window:
        reachable = window
    if reachable is None:
        selected = cap
    elif cap is None:
        selected = reachable
    else:
        selected = min(reachable, cap)
    return {
        "source": source,
        "query": query,
        "matched": matched,
        "matched_is_estimate": estimate,
        "max_results": cap,
        "selected": selected,
        "truncated": matched is not None
        and selected is not None
        and selected < matched,
        "samples": samples,
        "notes": notes or [],
    }


def preview_id_list(
    source: str,
    ids: list[str],
    key: str = "id",
    *,
    max_results: int | None = None,
    sample_size: int = SAMPLE_SIZE,
) -> dict[str, Any]:
    """Preview a fetch of a list of IDs, without asking the source."""
    unique = list(dict.fromkeys(ids))
    samples = [
        sample(i, **({key: i} if key in ("doi", "pmcid", "pmid") else {}))
        for i in unique[: min(sample_size, max_results or sample_size)]
    ]
    return _preview(source, None, len(unique), max_results, samples)


def preview_pmc(
    query: str,
    *,
    email: str,
    api_key: str | None = None,
    max_results: int | None = 0,
    sample_size: int = SAMPLE_SIZE,
    types: TypeSelection = NO_TYPE_FILTERS,
) -> dict[str, Any]:
    """Preview a PubMed search for PMC full text.

    Raises:
        NCBIError: If the search or the summary lookup fails.
    """
    from .ncbi import NCBIClient

    with NCBIClient(email=email, api_key=api_key) as client:

        def page(term: str, size: int) -> tuple[list[str], int]:
            result = client.esearch(term, max_results=size)
            return result["idlist"][:size], result["count"]

        def count(term: str) -> int:
            return int(client.esearch(term, max_results=0)["count"])

        steps = types.steps("pmc", query)
        filtered = steps[-1][1]
        pmids, total = ranked_page(
            types.tiers("pmc", filtered), sample_size, page, count
        )
        records = client.summarize_pubmed(pmids, require_complete=True)
        removed = types.counts(steps, count, total)
    samples = [
        sample(
            str(r["pmcid"] or f"PMID{r['pmid']}"),
            title=r["title"],
            doi=r["doi"],
            pmcid=r["pmcid"],
            pmid=r["pmid"],
            date=r["date"],
        )
        | type_metadata({"pmc": r.get("publication_types", [])})
        for r in records
    ]
    preview = _preview(
        "pmc",
        filtered,
        total,
        max_results,
        samples,
        notes=["Only the selected papers with PMC full text are downloaded."],
    )

    if removed:
        preview["type_filters_removed"] = removed
    return preview


def europepmc_sample(article: Any) -> dict[str, Any]:
    """A sample paper from a Europe PMC search result."""
    return sample(
        article.id_for_filename,
        title=article.title,
        doi=article.doi,
        pmcid=article.pmcid,
        pmid=article.pmid,
        date=article.first_publication_date or article.pub_year,
    ) | type_metadata({"europepmc": article.publication_types})


def preview_expansion_seeds(
    seed_stats: dict[str, Any], max_results: int | None
) -> dict[str, Any] | None:
    """Preview the seed search of a citation expansion plan, from the plan.

    None for a plan saved without its seed hit count and samples.
    """
    matched = seed_stats.get("matched")
    samples = seed_stats.get("samples")
    if not isinstance(matched, int) or not isinstance(samples, list):
        return None
    preview = _preview(
        "europepmc",
        seed_stats.get("query"),
        matched,
        max_results,
        samples,
        notes=["Only the selected papers with a PMC ID are downloaded."],
    )

    if seed_stats.get("type_filters_removed"):
        preview["type_filters_removed"] = seed_stats["type_filters_removed"]
    return preview


def preview_europepmc(
    query: str | None = None,
    *,
    pmcids: list[str] | None = None,
    max_results: int | None = 0,
    sample_size: int = SAMPLE_SIZE,
    types: TypeSelection = NO_TYPE_FILTERS,
) -> dict[str, Any]:
    """Preview a Europe PMC search, or a list of PMC IDs.

    Raises:
        requests.RequestException: If the search fails.
    """
    from .common import normalize_pmcid
    from .europepmc import EuropePMCClient, _PartialSearchPage

    if pmcids is not None:
        valid = []
        for pmcid in pmcids:
            try:
                valid.append(normalize_pmcid(pmcid))
            except ValueError:
                continue
        if not types:
            return preview_id_list(
                "europepmc",
                valid,
                "pmcid",
                max_results=max_results,
                sample_size=sample_size,
            )
        import requests

        ids = list(dict.fromkeys(valid))
        found, failed = EuropePMCClient()._lookup_ids(ids, "PMCID")
        if failed:
            raise requests.RequestException(
                "Could not check publication types for all requested IDs"
            )
        articles, removed = types.select(
            (found[id_] for id_ in ids if id_ in found), lambda a: a.publication_types
        )
        result = _preview(
            "europepmc",
            None,
            len(articles),
            max_results,
            [
                europepmc_sample(a)
                for a in articles[: min(sample_size, max_results or sample_size)]
            ],
        )
        result["type_filters_removed"] = removed
        return result

    client = EuropePMCClient()

    def page(term: str, size: int) -> tuple[list[Any], int]:
        try:
            hits, _, hits_total = client.search(
                term, page_size=size, result_type="core", raise_on_error=True
            )
        except _PartialSearchPage as exc:
            hits, _, hits_total = exc.page
        return hits[:size], hits_total

    def count(term: str) -> int:
        return page(term, 1)[1]

    steps = types.steps("europepmc", query or "")
    filtered = steps[-1][1]
    articles, total = ranked_page(
        types.tiers("europepmc", filtered), sample_size, page, count
    )
    removed = types.counts(steps, count, total)
    samples = [europepmc_sample(a) for a in articles[:sample_size]]
    preview = _preview(
        "europepmc",
        filtered,
        total,
        max_results,
        samples,
        notes=["Only the selected papers with a PMC ID are downloaded."],
    )

    if removed:
        preview["type_filters_removed"] = removed
    return preview


def preprint_dates(
    start_date: str | None, end_date: str | None, days: int | None
) -> tuple[str, str]:
    """The posting-date interval a bioRxiv or medRxiv listing covers."""
    from .biorxiv import listing_dates

    return listing_dates(start_date, end_date, days)


def preview_preprints(
    server: str,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    category: str | None = None,
    days: int | None = None,
    dois: list[str] | None = None,
    search_query: str | None = None,
    max_results: int | None = 100,
    sample_size: int = SAMPLE_SIZE,
) -> dict[str, Any]:
    """Preview a bioRxiv or medRxiv fetch.

    A listing by posting date is counted by the server. A search by terms
    is counted by Europe PMC, before the fetch looks each preprint up on
    the server and checks its category, so its count is an estimate.

    Raises:
        requests.RequestException: If the listing or search fails.
    """
    from .biorxiv import BiorxivClient
    from .europepmc import EuropePMCClient, _PartialSearchPage

    if dois:
        client = BiorxivClient(server=server)  # type: ignore[arg-type]
        return preview_id_list(server, [client.normalize_doi(d) for d in dois], "doi")

    client = BiorxivClient(server=server)  # type: ignore[arg-type]
    if search_query:
        if days:
            start_date, end_date = preprint_dates(None, None, days)
        query = client.europepmc_query(search_query, start_date, end_date)
        try:
            hits, _, total = EuropePMCClient().search(
                query, page_size=sample_size, result_type="lite", raise_on_error=True
            )
        except _PartialSearchPage as exc:
            hits, _, total = exc.page
        samples = [
            sample(
                h.doi or h.id_for_filename,
                title=h.title,
                doi=h.doi,
                date=h.first_publication_date or h.pub_year,
            )
            for h in hits[:sample_size]
        ]
        note = (
            f"Counted by Europe PMC; the fetch keeps the matches it finds on {server}"
        )
        if category:
            note += f" in category {category}"
        return _preview(
            server,
            query,
            total,
            max_results,
            samples,
            estimate=True,
            notes=[note + "."],
        )

    start, end = preprint_dates(start_date, end_date, days)
    articles, total = client.first_listing_page(start, end, category)
    samples = [
        sample(a.doi, title=a.title, doi=a.doi, date=a.date)
        for a in articles[:sample_size]
    ]
    query_params = {"start_date": start, "end_date": end, "category": category}
    return _preview(server, query_params, total, max_results, samples)


def preview_arxiv(
    query: str,
    *,
    max_results: int | None = 100,
    sample_size: int = SAMPLE_SIZE,
) -> dict[str, Any]:
    """Preview an arXiv search.

    Raises:
        requests.RequestException: If the search fails.
        xml.etree.ElementTree.ParseError: If arXiv's answer can't be read.
    """
    from .arxiv import ArxivClient

    client = ArxivClient()
    articles, _, total = client._search_page(query, 0, sample_size)
    samples = [
        sample(
            a.arxiv_id,
            title=" ".join(a.title.split()),
            doi=a.doi,
            date=a.published,
        )
        for a in articles[:sample_size]
    ]
    notes = []
    window = client.RESULT_WINDOW
    if total is not None and total > window:
        notes.append(f"arXiv returns at most {window:,} results for one query.")
    return _preview(
        "arxiv", query, total, max_results, samples, window=window, notes=notes
    )


def preview_chemrxiv(
    *,
    term: str | None = None,
    category_ids: list[int] | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    item_ids: list[str] | None = None,
    max_results: int | None = 100,
    sample_size: int = SAMPLE_SIZE,
) -> dict[str, Any]:
    """Preview a ChemRxiv search (through Crossref), or a list of IDs.

    Raises:
        requests.RequestException: If the search fails.
    """
    from .chemrxiv import ChemrxivClient

    if item_ids:
        return preview_id_list("chemrxiv", item_ids)
    client = ChemrxivClient()
    rows, total, _ = client._search_page(
        term, category_ids, date_from, date_to, sample_size
    )
    articles = [a for row in rows if (a := client._parse_item(row)) is not None]
    samples = [
        sample(a.item_id, title=a.title, doi=a.doi, date=a.published_date)
        for a in articles[:sample_size]
    ]
    query = {"term": term, "date_from": date_from, "date_to": date_to}
    return _preview("chemrxiv", query, total, max_results, samples, window=10_000)


def preview_osti(
    *,
    query: str | None = None,
    author: str | None = None,
    product_types: list[str] | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    osti_ids: list[str] | None = None,
    max_results: int | None = 100,
    sample_size: int = SAMPLE_SIZE,
    types: TypeSelection = NO_TYPE_FILTERS,
) -> dict[str, Any]:
    """Preview an OSTI.GOV search for records with full text, or a list of IDs.

    Raises:
        requests.RequestException: If the search fails.
        ValueError: If a date or the author is written wrongly.
    """
    from .osti import OstiClient

    if osti_ids:
        return preview_id_list("osti", osti_ids)
    client = OstiClient()
    params = client.search_params(query, author, product_types, date_from, date_to)
    if types:
        records, removed = types.select(
            client.iter_search(query, author, product_types, date_from, date_to),
            lambda r: [r.product_type],
        )
        total = len(records)
    else:
        raw, total = client._search_page(params, 1, sample_size)
        records = [client.parse_record(row) for row in raw]
        removed = {}
    samples = []
    for record in records[:sample_size]:
        samples.append(
            sample(
                record.osti_id,
                title=record.title,
                doi=record.doi,
                date=record.publication_date,
            )
            | type_metadata(
                {"osti": [record.product_type] if record.product_type else []}
            )
        )
    result = _preview("osti", params, total, max_results, samples)
    if removed:
        result["type_filters_removed"] = removed
    return result


def preview_author_matches(
    source: str,
    config: SearchConfig,
    matcher: AuthorMatcher,
    *,
    email: str | None = None,
    api_key: str | None = None,
    workspace: Workspace | None = None,
    max_results: int | None = None,
    sample_size: int = SAMPLE_SIZE,
) -> dict[str, Any]:
    """Read metadata up to the request's cap and report every author decision."""
    from .authors import AuthorPaper
    from .europepmc import EuropePMCClient
    from .ncbi import NCBIClient
    from .osti import OstiClient

    limit = config.result_limit(source) if max_results is None else max_results
    types = config.type_selection
    query: Any
    if source == "pmc":
        if not email:
            raise ValueError("NCBI email required for the pmc source")
        steps = types.steps(source, config.to_pubmed_query(filter_types=False))
        query = steps[-1][1]
        with NCBIClient(email=email, api_key=api_key) as client:

            def pubmed_count(term: str) -> int:
                return int(client.esearch(term, max_results=0)["count"])

            pmids, total = ranked_page(
                types.tiers(source, query), limit, client.search_pubmed, pubmed_count
            )
            removed = types.counts(steps, pubmed_count, total)
            papers = [AuthorPaper.from_pubmed(n) for n in client.pubmed_records(pmids)]
    elif source == "europepmc":
        steps = types.steps(source, config.to_europepmc_query(filter_types=False))
        query = steps[-1][1]
        client_epmc = EuropePMCClient()

        def epmc_count(term: str) -> int:
            return client_epmc.search(
                term, page_size=1, result_type="lite", raise_on_error=True
            )[2]

        total = epmc_count(query)
        removed = types.counts(steps, epmc_count, total)
        records = ordered_items(
            types.tiers(source, query),
            limit or None,
            lambda term, cap: client_epmc.iter_search(
                term, max_results=cap, raise_on_error=True
            ),
        )
        papers = [AuthorPaper.from_epmc(a) for a in records]
    else:
        params = config.to_osti_params()
        params.pop("max_results")
        client_osti = OstiClient()
        query = client_osti.search_params(**params)
        osti_records = client_osti.iter_search(
            **params, max_results=None if types else limit or None
        )
        if types:
            matches, removed = types.select(osti_records, lambda r: [r.product_type])
            total = len(matches)
            papers = [AuthorPaper.from_osti(r) for r in matches[: limit or None]]
        else:
            _, total = client_osti._search_page(query, 1, 1)
            removed = {}
            papers = [AuthorPaper.from_osti(r) for r in osti_records]
    rows = matcher.select(papers, workspace, save=False)
    result = _preview(
        source,
        query,
        total,
        limit,
        [
            sample(r["id"], title=r["title"]) | type_metadata(r["source_types"])
            for r in rows
            if r["accepted"]
        ][:sample_size],
    )
    if removed:
        result["type_filters_removed"] = removed
    result["author_matches"] = rows
    result["selected"] = sum(r["accepted"] for r in rows)
    return result


def preview_source(
    source: str,
    config: SearchConfig,
    *,
    email: str | None = None,
    api_key: str | None = None,
    sample_size: int = SAMPLE_SIZE,
    workspace: Workspace | None = None,
) -> dict[str, Any]:
    """Preview one source of a search config, as ``unified_fetch`` searches it.

    Raises:
        ValueError: For an unknown source, or pmc without an email.
        requests.RequestException, NCBIError: If the search fails.
    """
    limit = config.result_limit(source)
    if source in ("arxiv", "biorxiv", "medrxiv", "chemrxiv") and config.type_selection:
        # These servers list preprints. Apply the same filter to every hit and
        # use the uncapped source total for the count in a preview.
        from dataclasses import replace

        unfiltered = preview_source(
            source,
            replace(config, include_types=[], exclude_types=[], prefer_types=[]),
            email=email,
            api_key=api_key,
            sample_size=sample_size,
        )
        kept, removed = config.type_selection.select(
            ["Preprint"], lambda label: [label]
        )
        unfiltered["type_filters_removed"] = {
            key: (unfiltered["matched"] if dropped else 0)
            for key, dropped in removed.items()
        }
        if not kept:
            unfiltered.update(matched=0, selected=0, samples=[], truncated=False)
        else:
            for paper in unfiltered["samples"]:
                paper.update(type_metadata({source: ["Preprint"]}))
        return unfiltered
    matcher = config.author_matcher(source)
    if matcher:
        return preview_author_matches(
            source,
            config,
            matcher,
            email=email,
            api_key=api_key,
            sample_size=sample_size,
            workspace=workspace,
        )
    if source == "pmc":
        if not email:
            raise ValueError("NCBI email required for the pmc source")
        return preview_pmc(
            config.to_pubmed_query(filter_types=False),
            email=email,
            api_key=api_key,
            types=config.type_selection,
            max_results=limit,
            sample_size=sample_size,
        )
    if source == "europepmc":
        return preview_europepmc(
            config.to_europepmc_query(filter_types=False),
            max_results=limit,
            sample_size=sample_size,
            types=config.type_selection,
        )
    if source in ("biorxiv", "medrxiv"):
        return preview_preprints(
            source, sample_size=sample_size, **config.to_biorxiv_params(source)
        )
    if source == "arxiv":
        return preview_arxiv(
            config.to_arxiv_query(), max_results=limit, sample_size=sample_size
        )
    if source == "chemrxiv":
        return preview_chemrxiv(sample_size=sample_size, **config.to_chemrxiv_params())
    if source == "osti":
        return preview_osti(
            sample_size=sample_size,
            types=config.type_selection,
            **config.to_osti_params(),
        )
    raise ValueError(f"Unknown source: {source}")
