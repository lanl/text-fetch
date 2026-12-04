"""Author identity metadata and explainable selection of same-name publications."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from unidecode import unidecode

from .checkpoint import compute_config_hash
from .publication_types import pubmed_labels, type_metadata

if TYPE_CHECKING:
    from xml.etree.ElementTree import Element

    from .europepmc import EuropePMCArticle
    from .osti import OstiRecord
    from .workspace import Workspace


def normalize_orcid(value: str) -> str:
    """Return a canonical ORCID iD, checking the ISO 7064 check digit."""
    if not isinstance(value, str):
        raise ValueError("ORCID must be a string")
    raw = re.sub(r"^https?://orcid\.org/", "", value.strip(), flags=re.I).upper()
    if not re.fullmatch(r"(?:\d{4}-){3}\d{3}[\dX]|\d{15}[\dX]", raw, re.ASCII):
        raise ValueError(f"Invalid ORCID iD: {value!r}")
    digits = raw.replace("-", "")
    total = 0
    for digit in digits[:-1]:
        total = (total + int(digit)) * 2
    check = (12 - total % 11) % 11
    if digits[-1] != ("X" if check == 10 else str(check)):
        raise ValueError(f"Invalid ORCID check digit: {value!r}")
    return "-".join(digits[i : i + 4] for i in range(0, 16, 4))


def _source_orcid(value: Any) -> str:
    try:
        return normalize_orcid(value)
    except ValueError:
        return ""


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", unidecode(text).lower())


@dataclass
class Author:
    surname: str
    given: str
    orcid: str = ""
    affiliations: tuple[str, ...] = ()

    @property
    def key(self) -> str:
        """Normalize names from structured sources to PubMed surname and initials."""
        return " ".join([*_words(self.surname), self.initials]).strip()

    @property
    def initials(self) -> str:
        words = _words(self.given)
        if len(words) == 1 and self.given.isupper() and len(words[0]) <= 3:
            return words[0]
        return "".join(w[0] for w in words)


def _source_name(value: str) -> Author:
    """Read an author in surname-first source notation."""
    if "," in value:
        surname, given = value.split(",", 1)
    else:
        surname, _, given = value.strip().rpartition(" ")
        if not surname:
            surname, given = given, ""
    return Author(surname.strip(), given.strip())


def epmc_author(raw: dict[str, Any]) -> Author:
    ident = raw.get("authorId") or {}
    detail = raw.get("authorAffiliationDetailsList")
    affiliations = detail.get("authorAffiliation") if isinstance(detail, dict) else []
    if not isinstance(affiliations, list):
        affiliations = []
    return Author(
        raw.get("lastName") or "",
        raw.get("firstName") or (raw.get("initials") or "").upper(),
        _source_orcid(ident.get("value"))
        if isinstance(ident, dict) and str(ident.get("type", "")).upper() == "ORCID"
        else "",
        tuple(
            a["affiliation"]
            for a in affiliations
            if isinstance(a, dict) and isinstance(a.get("affiliation"), str)
        ),
    )


def osti_author(value: str) -> Author:
    person = _source_name(re.split(r" \[| \(ORCID:", value, maxsplit=1)[0])
    identifier = re.search(r"\(ORCID:\s*([^)]*)\)", value, re.I)
    person.orcid = _source_orcid(identifier[1]) if identifier else ""
    person.affiliations = tuple(re.findall(r"\[([^\]]+)\]", value))
    return person


@dataclass
class AuthorPaper:
    id: str
    title: str
    abstract: str
    authors: list[Author]
    publication_types: list[str] = field(default_factory=list)

    @classmethod
    def from_pubmed(cls, node: Element) -> AuthorPaper:
        citation = node.find("MedlineCitation")
        if citation is None:
            citation = node.find("BookDocument")
        if citation is None or not (pmid := citation.findtext("PMID")):
            raise ValueError("PubMed record has no PMID")
        article = citation.find("Article")
        if article is None:
            article = citation
        authors = []
        for item in article.findall("./AuthorList/Author"):
            authors.append(
                Author(
                    item.findtext("LastName", ""),
                    item.findtext("ForeName") or item.findtext("Initials", "").upper(),
                    _source_orcid(item.findtext("Identifier[@Source='ORCID']")),
                    tuple(
                        "".join(a.itertext())
                        for a in item.findall("AffiliationInfo/Affiliation")
                    ),
                )
            )
        title = article.find("ArticleTitle")
        return cls(
            "pmid:" + pmid,
            "".join(title.itertext()) if title is not None else "",
            " ".join(
                "".join(a.itertext())
                for a in article.findall("./Abstract/AbstractText")
            ),
            authors,
            pubmed_labels(node),
        )

    @classmethod
    def from_epmc(cls, article: EuropePMCArticle) -> AuthorPaper:
        identifier = (
            f"pmid:{article.pmid}"
            if article.pmid
            else f"pmcid:{article.pmcid}"
            if article.pmcid
            else f"epmc:{article.source}:{article.id}"
        )
        return cls(
            identifier,
            article.title,
            article.abstract,
            article.author_details,
            article.publication_types,
        )

    @classmethod
    def from_osti(cls, record: OstiRecord) -> AuthorPaper:
        return cls(
            f"osti:{record.osti_id}",
            record.title,
            record.abstract,
            record.author_details,
            [record.product_type] if record.product_type else [],
        )


@dataclass
class AuthorPolicy:
    """Evidence and overrides for an author's name search."""

    minimum_score: int = 2
    affiliations: list[str] = field(default_factory=list)
    coauthors: list[str] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)
    accept: list[str] = field(default_factory=list)
    reject: list[str] = field(default_factory=list)

    @classmethod
    def parse(cls, value: Any) -> AuthorPolicy:
        if not isinstance(value, dict) or set(value) - set(cls.__dataclass_fields__):
            raise ValueError(
                "author_disambiguation must be an object with known evidence fields"
            )
        policy = cls(**value)
        if (
            isinstance(policy.minimum_score, bool)
            or not isinstance(policy.minimum_score, int)
        ) or not 1 <= policy.minimum_score <= 5:
            raise ValueError(
                "author_disambiguation.minimum_score must be an integer from 1 to 5"
            )
        for name in ("affiliations", "coauthors", "topics", "accept", "reject"):
            values = getattr(policy, name)
            if not isinstance(values, list) or not all(
                isinstance(v, str) and v.strip() for v in values
            ):
                raise ValueError(
                    f"author_disambiguation.{name} must be a list of nonempty strings"
                )
        if set(policy.accept) & set(policy.reject):
            raise ValueError(
                "The same author candidate cannot be both accepted and rejected"
            )
        return policy


@dataclass
class AuthorMatcher:
    name: str
    orcid: str | None
    policy: AuthorPolicy
    source: str

    @property
    def key(self) -> str:
        return compute_config_hash(asdict(self))

    def _named(self, author: Author) -> bool:
        person = _source_name(self.name)
        if _words(author.surname) != _words(person.surname):
            return False
        if not person.given:
            return True
        # Name queries use PubMed initials ("wang j", "smith jm") or
        # OSTI's "Last, First" spelling.
        initials = (
            person.initials if "," in self.name else "".join(_words(person.given))
        )
        return bool(author.initials and author.initials.startswith(initials))

    def decide(
        self, papers: Sequence[AuthorPaper], history: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """Use ORCID-confirmed papers as examples for the rest of this search."""
        previous = history.setdefault("decisions", {})
        anchors = {
            key: row["anchor"] for key, row in previous.items() if "anchor" in row
        }
        for paper in papers:
            target = [a for a in paper.authors if self.orcid and a.orcid == self.orcid]
            if not target or paper.id in self.policy.reject or paper.id in previous:
                continue
            anchors[paper.id] = {
                "affiliations": [s for a in target for s in a.affiliations],
                "coauthors": sorted(
                    {a.key for a in paper.authors if a not in target and a.surname}
                ),
                "topics": sorted(self._topic_words(paper)),
            }
        affiliations = {s.casefold() for s in self.policy.affiliations}
        coauthors = {" ".join(_words(s)) for s in self.policy.coauthors}
        topic_examples = []
        for known in anchors.values():
            affiliations.update(s.casefold() for s in known["affiliations"])
            coauthors.update(known["coauthors"])
            topic_examples.append(set(known["topics"]))
        rows = []
        for paper in papers:
            if paper.id in previous:
                rows.append(previous[paper.id])
                continue
            names = [a for a in paper.authors if self._named(a)]
            confirmed = any(self.orcid and a.orcid == self.orcid for a in paper.authors)
            eligible = [
                a
                for a in names
                if not self.orcid or not a.orcid or a.orcid == self.orcid
            ]
            evidence: dict[str, Any] = {}
            score = 0
            if confirmed:
                score, evidence["orcid"] = 5, self.orcid
            elif names and not eligible:
                evidence["conflicting_orcids"] = sorted({a.orcid for a in names})
            elif eligible:
                evidence["name"] = self.name
                found_aff = sorted(
                    {
                        s
                        for a in eligible
                        for s in a.affiliations
                        if any(term in s.casefold() for term in affiliations)
                    }
                )
                if found_aff:
                    evidence["affiliations"] = found_aff
                    score += 2
                found_co = sorted(
                    {
                        a.key
                        for a in paper.authors
                        if a not in names and a.key in coauthors
                    }
                )
                if found_co:
                    evidence["coauthors"] = found_co
                    score += 2
                text = " ".join(_words(paper.title + " " + paper.abstract))
                topics = [
                    t
                    for t in self.policy.topics
                    if f" {' '.join(_words(t))} " in f" {text} "
                ]
                words = self._topic_words(paper)
                shared = max(
                    (words & example for example in topic_examples),
                    key=len,
                    default=set(),
                )
                if topics or len(shared) >= 3:
                    evidence["topics"] = topics or sorted(shared)
                    score += 1
            accepted = score >= self.policy.minimum_score
            if paper.id in self.policy.accept or paper.id in self.policy.reject:
                accepted = paper.id in self.policy.accept
                evidence["override"] = "accept" if accepted else "reject"
            row = dict(
                id=paper.id,
                title=paper.title,
                score=score,
                evidence=evidence,
                accepted=accepted,
            )
            if paper.id in anchors:
                row["anchor"] = anchors[paper.id]
            previous[paper.id] = row
            rows.append(row)
        return rows

    @staticmethod
    def _topic_words(paper: AuthorPaper) -> set[str]:
        # Compare paper titles to avoid common abstract boilerplate.
        stop = {
            "with",
            "from",
            "using",
            "study",
            "analysis",
            "between",
            "their",
            "effects",
            "effect",
            "characterization",
            "studies",
            "based",
        }
        return {w for w in _words(paper.title) if len(w) >= 4 and w not in stop}

    def select(
        self, papers: Iterable[AuthorPaper], workspace: Workspace | None, *, save: bool
    ) -> list[dict[str, Any]]:
        items = list(papers)
        if workspace is not None and save:
            decisions = workspace.record_author_decisions(self.key, self, items)
        else:
            history = (
                workspace.get_author_decisions(self.key)
                if workspace is not None
                else {}
            )
            decisions = self.decide(items, history)
        return [
            row | type_metadata({self.source: paper.publication_types})
            for paper, row in zip(items, decisions, strict=True)
        ]
