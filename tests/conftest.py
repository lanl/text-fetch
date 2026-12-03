"""Pytest fixtures for text-fetch tests."""

import os
import subprocess
from pathlib import Path

import pytest


@pytest.fixture
def windows_rename(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make Path.rename refuse to overwrite an existing file, as on Windows.

    On macOS and Linux, rename replaces the target, so code that relies on
    that passes locally and fails on Windows.
    """

    def rename(self: Path, target: str | Path) -> Path:
        if Path(target).exists():
            raise FileExistsError(f"Cannot create a file that exists: {target}")
        os.rename(self, target)
        return Path(target)

    monkeypatch.setattr(Path, "rename", rename)


@pytest.fixture
def refuse_paths(monkeypatch: pytest.MonkeyPatch) -> set[Path]:
    """Refuse to delete, rename or replace the paths a test adds to this set.

    As for a locked file (held open on Windows, ``chflags uchg`` on macOS),
    an existing path can't be deleted or renamed, and nothing can be renamed
    to the path, whether or not it exists (a folder that refuses the name).
    Opening the file still works, as for a file held open on Windows.
    """
    refused: set[Path] = set()

    def is_refused(path: str | os.PathLike) -> bool:
        key = os.path.normcase(os.path.abspath(os.fspath(path)))
        return key in {os.path.normcase(os.path.abspath(p)) for p in refused}

    def refuse(path: str | os.PathLike) -> None:
        raise PermissionError(1, "Operation not permitted", os.fspath(path))

    def deleting(real):
        def delete(path, *args, **kwargs):
            if is_refused(path) and os.path.lexists(path):
                refuse(path)
            return real(path, *args, **kwargs)

        return delete

    def moving(real):
        def move(src, dst, *args, **kwargs):
            if (is_refused(src) and os.path.lexists(src)) or is_refused(dst):
                refuse(src)
            return real(src, dst, *args, **kwargs)

        return move

    for name in ("unlink", "remove"):
        monkeypatch.setattr(os, name, deleting(getattr(os, name)))
    for name in ("replace", "rename"):
        monkeypatch.setattr(os, name, moving(getattr(os, name)))
    return refused


class ReadOnlyFiles:
    """Files marked read-only, tracked by identity so the mark survives a rename."""

    def __init__(self) -> None:
        self._marked: set[tuple[int, int]] = set()

    @staticmethod
    def _identity(path: str | os.PathLike) -> tuple[int, int] | None:
        try:
            st = os.lstat(path)
        except OSError:
            return None
        return st.st_dev, st.st_ino

    def add(self, path: str | os.PathLike) -> None:
        identity = self._identity(path)
        assert identity is not None, path
        self._marked.add(identity)

    def clear(self) -> None:
        self._marked.clear()

    def __contains__(self, path: object) -> bool:
        if not isinstance(path, (str, os.PathLike)):
            return False
        return self._identity(path) in self._marked


@pytest.fixture
def read_only_files(monkeypatch: pytest.MonkeyPatch) -> ReadOnlyFiles:
    """Mark the files a test adds read-only, as Windows does.

    A file with the read-only attribute can be read and renamed, and keeps
    the attribute under its new name, but can't be deleted, opened for
    writing, or replaced by a rename.
    """
    marked = ReadOnlyFiles()

    def refuse(path: str | os.PathLike) -> None:
        raise PermissionError(13, "Access is denied", os.fspath(path))

    def deleting(real):
        def delete(path, *args, **kwargs):
            if path in marked:
                refuse(path)
            return real(path, *args, **kwargs)

        return delete

    def moving(real):
        def move(src, dst, *args, **kwargs):
            if dst in marked:
                refuse(dst)
            return real(src, dst, *args, **kwargs)

        return move

    def opening(real):
        def open_for(path, flags, *args, **kwargs):
            if flags & (os.O_WRONLY | os.O_RDWR) and path in marked:
                refuse(path)
            return real(path, flags, *args, **kwargs)

        return open_for

    for name in ("unlink", "remove"):
        monkeypatch.setattr(os, name, deleting(getattr(os, name)))
    for name in ("replace", "rename"):
        monkeypatch.setattr(os, name, moving(getattr(os, name)))
    monkeypatch.setattr(os, "open", opening(os.open))
    return marked


@pytest.fixture
def sample_tei_xml() -> str:
    """Minimal TEI XML with bibliographic metadata."""
    return """<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <teiHeader>
    <fileDesc>
      <titleStmt>
        <title>Sample Paper Title</title>
      </titleStmt>
      <sourceDesc>
        <biblStruct>
          <analytic>
            <title type="main">Sample Paper Title</title>
            <author>
              <persName>
                <forename>John</forename>
                <surname>Smith</surname>
              </persName>
            </author>
            <idno type="DOI">10.1234/example.2024</idno>
          </analytic>
          <monogr>
            <title level="j">Journal of Examples</title>
            <imprint>
              <date when="2024-01-15"/>
            </imprint>
          </monogr>
        </biblStruct>
      </sourceDesc>
    </fileDesc>
  </teiHeader>
  <text>
    <body>
      <p>This is the body text.</p>
    </body>
  </text>
</TEI>"""


@pytest.fixture
def sample_tei_with_pmid() -> str:
    """TEI XML with PMID and PMCID."""
    return """<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <teiHeader>
    <fileDesc>
      <sourceDesc>
        <biblStruct>
          <analytic>
            <title type="main">PubMed Paper</title>
            <author>
              <persName>
                <surname>Hlavacek</surname>
              </persName>
            </author>
            <idno type="DOI">10.1016/j.cell.2024.01.001</idno>
            <idno type="PMID">12345678</idno>
            <idno type="PMCID">PMC9876543</idno>
          </analytic>
          <monogr>
            <title level="j">Cell</title>
            <imprint>
              <date when="2024"/>
            </imprint>
          </monogr>
        </biblStruct>
      </sourceDesc>
    </fileDesc>
  </teiHeader>
</TEI>"""


@pytest.fixture
def minimal_tei_xml() -> str:
    """Minimal valid TEI with no metadata."""
    return '<?xml version="1.0"?><TEI xmlns="http://www.tei-c.org/ns/1.0"/>'


@pytest.fixture
def sample_pdf_path(tmp_path):
    """Create a minimal PDF file for testing.

    Note: This creates a valid PDF structure but contains no real content.
    For actual PDF processing tests, use real PDFs from Manuscripts/.
    """
    pdf_content = b"""%PDF-1.4
1 0 obj
<< /Type /Catalog /Pages 2 0 R >>
endobj
2 0 obj
<< /Type /Pages /Kids [3 0 R] /Count 1 >>
endobj
3 0 obj
<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>
endobj
xref
0 4
0000000000 65535 f 
0000000009 00000 n 
0000000058 00000 n 
0000000115 00000 n 
trailer
<< /Size 4 /Root 1 0 R >>
startxref
196
%%EOF
"""
    pdf_path = tmp_path / "test.pdf"
    pdf_path.write_bytes(pdf_content)
    return pdf_path


@pytest.fixture
def epmc_links_payload():
    """Build a Europe PMC citations or references response like the live API's.

    ``kind`` is "citations" or "references". Records carry only the fields the
    live endpoints return for linking (``id``, ``source``, ``title``), with an
    integer ``hitCount``; they have no ``doi``, ``pmid`` or ``pmcid`` keys.
    """

    def build(
        kind: str,
        records: list[tuple[str, str]],
        hit_count: int | None = None,
    ) -> dict:
        item_key = kind[:-1]
        items = [
            {"id": rec_id, "source": source, "title": f"Paper {rec_id}"}
            for source, rec_id in records
        ]
        return {
            "version": "6.9",
            "hitCount": len(items) if hit_count is None else hit_count,
            "request": {"id": "1", "source": "MED", "offSet": 0, "pageSize": 1000},
            f"{item_key}List": {item_key: items},
        }

    return build


_EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
_EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
_JATS = (
    "<pmc-articleset><article><front><article-meta><title-group>"
    "<article-title>T</article-title></title-group></article-meta></front>"
    "</article></pmc-articleset>"
)


@pytest.fixture
def set_update_date():
    """Set the date ``--update`` starts from for one source of a workspace.

    ``set_update_date(ws, "europepmc", "2025-06-01")``
    """

    from text_fetch.checkpoint import compute_config_hash

    def set_date(ws, source: str, date: str, config: dict | None = None) -> None:
        ws.update_source_record(
            source,
            0,
            config_hash=compute_config_hash(config) if config else None,
            searched_at=f"{date}T12:00:00+00:00",
        )

    return set_date


@pytest.fixture
def no_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip the API rate limits' waits; the APIs are mocked."""
    from text_fetch.common import RateLimiter

    monkeypatch.setattr(RateLimiter, "wait", lambda self: None)


class ExpansionApis:
    """Mocked Europe PMC and NCBI APIs for one seed and its references.

    The seed is MED/1 (PMC1). Its references are MED records with no
    ``pmcid`` field, as the live API returns them: PMID 10 + n has PMCID
    PMC(10 + n), PMID 99 has none, and PPR9 is a preprint.
    """

    def __init__(self, requests_mock, n_references: int = 2) -> None:
        import re
        from urllib.parse import parse_qs, urlsplit

        self.pmcids = {str(10 + n): f"PMC{10 + n}" for n in range(1, n_references + 1)}
        self.references = [{"id": pmid, "source": "MED"} for pmid in self.pmcids]
        self.references += [
            {"id": "99", "source": "MED"},
            {"id": "PPR9", "source": "PPR"},
        ]
        self.downloads: list[str] = []
        self.fail_at: str | None = None  # PMCID whose download is interrupted
        self.fail_lookup: set[str] = set()  # PMCIDs whose metadata lookup fails
        self.fail_pmid_lookup = False  # PMID-to-PMCID lookups fail
        self.fail_seed_searches: set[int] = set()  # Seed searches that fail (1 = first)
        self.seed_searches = 0
        seed = {
            "id": "1",
            "source": "MED",
            "pmid": "1",
            "pmcid": "PMC1",
            "doi": "10.1/1",
        }

        def search(request, context):
            query = parse_qs(urlsplit(request.url).query)["query"][0]
            if query.startswith("EXT_ID:"):
                if self.fail_pmid_lookup:
                    context.status_code = 500
                    return {}
                ids = query.split("(", 1)[1].split(")", 1)[0].split(" OR ")
                hits = [
                    {"id": i, "source": "MED", "pmid": i, "pmcid": self.pmcids.get(i)}
                    for i in ids
                    if i in self.pmcids or i == "99"
                ]
            elif query.upper().startswith("PMCID:"):
                wanted = query.removeprefix("PMCID:(").removesuffix(")").split(" OR ")
                hits = [
                    {"id": pmcid, "source": "PMC", "pmcid": pmcid}
                    for pmcid in wanted
                    if pmcid not in self.fail_lookup
                ]
                if self.fail_lookup.intersection(wanted):
                    # The first page returns known matches; its continuation fails.
                    if request.qs["cursormark"] != ["*"]:
                        context.status_code = 500
                        return {}
                    return {
                        "hitCount": len(wanted),
                        "nextCursorMark": "more",
                        "resultList": {"result": hits},
                    }
            else:
                self.seed_searches += 1
                if self.seed_searches in self.fail_seed_searches:
                    context.status_code = 500
                    return {}
                hits = [seed]
            return {"hitCount": len(hits), "resultList": {"result": hits}}

        def efetch(request, context):
            pmcid = "PMC" + request.qs["id"][0]
            if pmcid == self.fail_at:
                raise KeyboardInterrupt
            self.downloads.append(pmcid)
            return _JATS

        requests_mock.get(f"{_EPMC}/search", json=search)
        requests_mock.get(
            re.compile(r".*/references.*"),
            json=lambda request, context: {
                "hitCount": len(self.references),
                "referenceList": {"reference": self.references},
            },
        )
        requests_mock.get(_EFETCH, text=efetch)
        self.mock = requests_mock

    def expansion_requests(self) -> list[str]:
        """URLs of the seed searches and reference-list requests made."""
        from urllib.parse import parse_qs, urlsplit

        urls = []
        for request in self.mock.request_history:
            if "/references" in request.url:
                urls.append(request.url)
            elif "/search" in request.url:
                query = parse_qs(urlsplit(request.url).query)["query"][0]
                if not query.upper().startswith(("PMCID:", "EXT_ID:")):
                    urls.append(request.url)
        return urls


@pytest.fixture
def expansion_apis(requests_mock, no_rate_limit):
    """Make an ExpansionApis mock: ``expansion_apis(n_references=2)``."""

    def make(n_references: int = 2) -> ExpansionApis:
        return ExpansionApis(requests_mock, n_references)

    return make


class FakeOCRmyPDF:
    """Stands in for the `ocrmypdf` executable.

    A successful run writes ``b"OCR:" + input`` to the output path, so a test can
    tell OCR'd bytes from the original. `exit_codes` maps an input's bytes to the
    exit codes of successive runs on it (0 once the list runs out).
    """

    def __init__(self) -> None:
        self.argv: list[list[str]] = []
        self.inputs: list[bytes] = []
        self.exit_codes: dict[bytes, list[int]] = {}
        self.write_output = True

    def run(self, argv: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        source, target = Path(argv[-2]), Path(argv[-1])
        data = source.read_bytes()
        self.argv.append(list(argv))
        self.inputs.append(data)
        codes = self.exit_codes.get(data)
        code = codes.pop(0) if codes else 0
        if code:
            return subprocess.CompletedProcess(
                argv, code, "", f"   INFO - working\n  ERROR - fake failure {code}\n"
            )
        if self.write_output:
            target.write_bytes(b"OCR:" + data)
        return subprocess.CompletedProcess(argv, 0, "", "")


@pytest.fixture
def ocrmypdf_on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make `ocrmypdf` look installed without running anything."""
    monkeypatch.setattr("text_fetch.ocr.find_ocrmypdf", lambda: "/path/to/ocrmypdf")


@pytest.fixture
def fake_ocrmypdf(
    monkeypatch: pytest.MonkeyPatch, ocrmypdf_on_path: None
) -> FakeOCRmyPDF:
    """Replace the OCRmyPDF subprocess with `FakeOCRmyPDF`."""
    fake = FakeOCRmyPDF()
    monkeypatch.setattr("text_fetch.ocr.subprocess.run", fake.run)
    return fake
