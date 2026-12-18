"""Check discovery of the static guides served from the GitHub Pages project path."""

from pathlib import Path
from urllib.parse import urljoin, urlsplit

from defusedxml import ElementTree
from lxml import html


GUIDES = Path(__file__).resolve().parents[2] / "docs" / "html"
SITE = "https://aws-samples.github.io/sample-badgers/"


def test_canonical_guides_are_in_the_sitemap_and_reachable_from_home() -> None:
    links = {}
    for path in GUIDES.rglob("*.html"):
        page = html.parse(str(path))
        file_url = SITE + path.relative_to(GUIDES).as_posix()
        canonical = urljoin(file_url, "./") if path.name == "index.html" else file_url
        assert page.xpath('//link[@rel="canonical"]/@href') == [canonical], path
        links[canonical] = page.xpath("//a[@href]/@href")

    sitemap = ElementTree.parse(GUIDES / "sitemap.xml")
    ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    locations = [node.text for node in sitemap.findall("sm:url/sm:loc", ns)]
    assert sorted(locations) == sorted(links)

    reachable = set()
    pending = [SITE]
    while pending:
        current = pending.pop()
        if current in reachable:
            continue
        reachable.add(current)
        for href in links[current]:
            target = urlsplit(urljoin(current, href))._replace(query="", fragment="")
            url = target.geturl()
            if target.path.endswith("/index.html"):
                url = urljoin(url, "./")
            if url in links:
                pending.append(url)
    assert set(links) - reachable == set()
