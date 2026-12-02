"""Tests for shared helpers in text_fetch.common."""

from __future__ import annotations

import pytest

from text_fetch.common import file_identity, normalize_pmcid


class TestNormalizePmcid:
    """normalize_pmcid accepts any case of the PMC prefix and nothing else."""

    @pytest.mark.parametrize(
        "raw",
        ["PMC12345", "pmc12345", "Pmc12345", "pMc12345", "12345", " PMC12345\n"],
    )
    def test_accepts_prefix_in_any_case(self, raw: str) -> None:
        """Every spelling of the same PMCID normalizes to PMC12345."""
        assert normalize_pmcid(raw) == "PMC12345"

    def test_accepts_integer(self) -> None:
        """A bare integer (as some APIs return IDs) gets the prefix."""
        assert normalize_pmcid(12345) == "PMC12345"

    @pytest.mark.parametrize(
        "raw",
        ["PMCPMC1", "PMC", "", "  ", "PMC12a", "arxiv:2301.12345", "PMC 123", "١٢٣"],
    )
    def test_rejects_non_pmcids(self, raw: str) -> None:
        """Anything other than an optional PMC prefix plus ASCII digits raises."""
        with pytest.raises(ValueError, match="Invalid PMC ID"):
            normalize_pmcid(raw)


class TestFileIdentity:
    """Telling whether two paths name one saved file."""

    def test_links_to_one_file_share_its_identity(self, tmp_path) -> None:
        article = tmp_path / "a.jats.xml"
        article.write_text("<a/>")
        (tmp_path / "link.jats.xml").symlink_to(article)
        (tmp_path / "other.jats.xml").write_text("<a/>")
        identity = file_identity(article)
        assert identity is not None
        assert file_identity(tmp_path / "link.jats.xml") == identity
        assert file_identity(tmp_path / "other.jats.xml") != identity

    def test_no_identity_for_a_missing_file_or_a_folder(self, tmp_path) -> None:
        (tmp_path / "folder.jats.xml").mkdir()
        assert file_identity(tmp_path / "folder.jats.xml") is None
        assert file_identity(tmp_path / "missing.jats.xml") is None
