"""The address of a retired page leads to the page that took over."""

import importlib.util
import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
TOC = ROOT / "docs" / "myst.yml"
if not TOC.is_file():
    pytest.skip("the docs are not present", allow_module_level=True)
pytestmark = pytest.mark.docs

_spec = importlib.util.spec_from_file_location(
    "build_docs", ROOT / "scripts" / "build_docs.py"
)
assert _spec is not None and _spec.loader is not None
build_docs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_docs)


def _slug(path: str) -> str:
    """The address mystmd gives a file: its name, without a leading number."""
    return re.sub(r"^\d+_", "", Path(path).stem).replace("_", "-")


def test_old_addresses_are_free_and_new_ones_are_pages():
    pages = {_slug(p) for p in re.findall(r"file: (\S+)", TOC.read_text())}
    assert not pages & build_docs.REDIRECTS.keys()
    assert set(build_docs.REDIRECTS.values()) <= pages


def test_a_redirect_sends_the_reader_on(tmp_path):
    (tmp_path / "new").mkdir()
    (tmp_path / "new" / "index.html").write_text("<p>here</p>")
    build_docs.write_redirects(tmp_path, "/pyrox", {"old": "new"})
    page = (tmp_path / "old" / "index.html").read_text()
    assert 'content="0; url=/pyrox/new/"' in page
    assert build_docs.verify_links(tmp_path, "/pyrox") == []


def test_a_redirect_to_nowhere_is_a_broken_link(tmp_path):
    build_docs.write_redirects(tmp_path, "", {"old": "gone"})
    assert len(build_docs.verify_links(tmp_path)) == 1


def test_a_redirect_never_replaces_a_page(tmp_path):
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "index.html").write_text("<p>still here</p>")
    with pytest.raises(ValueError, match="page of the site"):
        build_docs.write_redirects(tmp_path, "", {"old": "new"})
