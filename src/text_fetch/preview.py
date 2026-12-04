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
    samples: list[dict[str, str | None]],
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


def preview_id_list(source: str, ids: list[str], key: str = "id") -> dict[str, Any]:
    """Preview a fetch of a list of IDs, without asking the source."""
    unique = list(dict.fromkeys(ids))
    samples = [
        sample(i, **({key: i} if key in ("doi", "pmcid", "pmid") else {}))
        for i in unique[:SAMPLE_SIZE]
    ]
    return _preview(source, None, len(unique), None, samples)


def preview_pmc(
    query: str,
    *,
    email: str,
    api_key: str | None = None,
    max_results: int | None = 0,
    sample_size: int = SAMPLE_SIZE,
) -> dict[str, Any]:
    """Preview a PubMed search for PMC full text.

    Raises:
        NCBIError: If the search or the summary lookup fails.
    """
    from .ncbi import NCBIClient

    with NCBIClient(email=email, api_key=api_key) as client:
        page = client.esearch(query, max_results=sample_size)
        records = client.summarize_pubmed(page["idlist"][:sample_size])
    samples = [
        sample(
            str(r["pmcid"] or f"PMID{r['pmid']}"),
            title=r["title"],
            doi=r["doi"],
            pmcid=r["pmcid"],
            pmid=r["pmid"],
            date=r["date"],
        )
        for r in records
    ]
    return _preview(
        "pmc",
        query,
        page["count"],
        max_results,
        samples,
        notes=["Only the selected papers with PMC full text are downloaded."],
    )


def europepmc_sample(article: Any) -> dict[str, str | None]:
    """A sample paper from a Europe PMC search result."""
    return sample(
        article.id_for_filename,
        title=article.title,
        doi=article.doi,
        pmcid=article.pmcid,
        pmid=article.pmid,
        date=article.first_publication_date or article.pub_year,
    )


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
    return _preview(
        "europepmc",
        seed_stats.get("query"),
        matched,
        max_results,
        samples,
        notes=["Only the selected papers with a PMC ID are downloaded."],
    )


def preview_europepmc(
    query: str | None = None,
    *,
    pmcids: list[str] | None = None,
    max_results: int | None = 0,
    sample_size: int = SAMPLE_SIZE,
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
        return preview_id_list("europepmc", valid, "pmcid")

    client = EuropePMCClient()
    try:
        articles, _, total = client.search(
            query or "", page_size=sample_size, result_type="lite", raise_on_error=True
        )
    except _PartialSearchPage as exc:
        articles, _, total = exc.page
    samples = [europepmc_sample(a) for a in articles[:sample_size]]
    return _preview(
        "europepmc",
        query,
        total,
        max_results,
        samples,
        notes=["Only the selected papers with a PMC ID are downloaded."],
    )


def preprint_dates(
    start_date: str | None, end_date: str | None, days: int | None
) -> tuple[str, str]:
    """The posting-date interval a bioRxiv or medRxiv listing covers."""
    from .biorxiv import _recent_dates

    if start_date and not end_date and not days:
        end_date = datetime.now().strftime("%Y-%m-%d")
    if days or not start_date or not end_date:
        return _recent_dates(days or 30)
    return start_date, end_date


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
    records, total = client._search_page(params, 1, sample_size)
    samples = []
    for raw in records[:sample_size]:
        record = client.parse_record(raw)
        samples.append(
            sample(
                record.osti_id,
                title=record.title,
                doi=record.doi,
                date=record.publication_date,
            )
        )
    return _preview("osti", params, total, max_results, samples)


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
    query: Any
    if source == "pmc":
        if not email:
            raise ValueError("NCBI email required for the pmc source")
        query = config.to_pubmed_query()
        with NCBIClient(email=email, api_key=api_key) as client:
            pmids, total = client.search_pubmed(query, limit)
            papers = [AuthorPaper.from_pubmed(n) for n in client.pubmed_records(pmids)]
    elif source == "europepmc":
        query = config.to_europepmc_query()
        client_epmc = EuropePMCClient()
        _, _, total = client_epmc.search(
            query, page_size=1, result_type="lite", raise_on_error=True
        )
        papers = [
            AuthorPaper.from_epmc(a)
            for a in client_epmc.iter_search(
                query, max_results=limit or None, raise_on_error=True
            )
        ]
    else:
        params = config.to_osti_params()
        params.pop("max_results")
        client_osti = OstiClient()
        query = client_osti.search_params(**params)
        _, total = client_osti._search_page(query, 1, 1)
        papers = [
            AuthorPaper.from_osti(r)
            for r in client_osti.iter_search(**params, max_results=limit or None)
        ]
    rows = matcher.select(papers, workspace, save=False)
    result = _preview(
        source,
        query,
        total,
        limit,
        [sample(r["id"], title=r["title"]) for r in rows if r["accepted"]][
            :sample_size
        ],
    )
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
            config.to_pubmed_query(),
            email=email,
            api_key=api_key,
            max_results=limit,
            sample_size=sample_size,
        )
    if source == "europepmc":
        return preview_europepmc(
            config.to_europepmc_query(), max_results=limit, sample_size=sample_size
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
        return preview_osti(sample_size=sample_size, **config.to_osti_params())
    raise ValueError(f"Unknown source: {source}")
