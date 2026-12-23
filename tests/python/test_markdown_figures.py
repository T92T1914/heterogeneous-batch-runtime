"""The figures in the README and in docs keep their own shape on a narrow screen."""
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]


class Figures(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.tags = []
        self.feed(text)
        self.close()

    def handle_starttag(self, tag, attrs):
        if tag in ("img", "source"):
            self.tags.append((tag, dict(attrs)))


def fixed_sizes(text):
    """Tags with a size that can stretch a figure.

    GitHub caps the width of an image to the screen but keeps a height attribute, on the img or on
    the source that replaces it. A source carries no width either, so the width on the img is the
    one place that sets the size of both editions.
    """
    return [(tag, name) for tag, attrs in Figures(text).tags
            for name in ("height", "width", "style") if name in attrs and (tag, name) != ("img", "width")]


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.relative_to(ROOT).as_posix())
def test_no_figure_has_a_fixed_height(page):
    assert fixed_sizes(page.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize("name, figure", [
    ("README.md", "docs/runtime-ownership-obscur"),
    ("docs/cuda-gen4-results.md", "cuda-gen4-forecast-obscur"),
    ("docs/cuda-split-results.md", "cuda-split-steps-obscur"),
])
def test_each_page_offers_its_narrow_edition(name, figure):
    tags = Figures((ROOT / name).read_text(encoding="utf-8")).tags
    narrow = [attrs for tag, attrs in tags if tag == "source" and attrs["srcset"] == figure + "-narrow.png"]
    assert [attrs["media"] for attrs in narrow] == ["(max-width: 680px)"]
    assert [attrs["src"] for tag, attrs in tags if tag == "img"] == [figure + ".png"]


@pytest.mark.parametrize("markup, found", [
    ('<picture><source srcset="a.png" width="960" height="1383"><img src="b.png" width="900"></picture>',
     [("source", "height"), ("source", "width")]),
    ('<img alt="more > less" src="b.png" width="900" height="858">', [("img", "height")]),
    ('<img src="b.png" style="height:858px">', [("img", "style")]),
    ('<picture><source srcset="a.png"><img src="b.png" width="900"></picture>', []),
])
def test_the_scan_finds_a_fixed_size(markup, found):
    assert fixed_sizes(markup) == found
