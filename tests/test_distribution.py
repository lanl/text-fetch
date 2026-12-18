"""Check the installed distribution and its public entry point."""

from importlib.metadata import distribution

import text_fetch


def test_distribution() -> None:
    package = distribution("chatty-text-fetch")
    assert package.version == text_fetch.__version__
    scripts = package.entry_points.select(group="console_scripts")
    assert scripts["text-fetch"].value == "text_fetch.cli:cli"
    assert all("@" not in dep for dep in package.requires or [])
