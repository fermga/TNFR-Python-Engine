"""Check rendered local links and preserved/current research anchors."""
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
import os
from tnfr.research.artifact_io import write_json_once

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids, self.links = set(), []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if "id" in values:
            self.ids.add(values["id"])
        if tag == "a":
            if "name" in values:
                self.ids.add(values["name"])
            if values.get("href"):
                self.links.append(values["href"])


def main():
    site = (ROOT / "site").resolve()
    files = {path for path in site.rglob("*") if path.is_file()}
    pages = {}
    for path in files:
        if path.suffix == ".html":
            parser = Page()
            parser.feed(path.read_text(encoding="utf-8"))
            pages[path] = parser
    ontology = site / "theory/EMERGENT_ONTOLOGY/index.html"
    program = site / "theory/RESEARCH_PROGRAM/index.html"
    native = site / "theory/nodal/NATIVE_FOUNDATIONAL_ACCOUNT/index.html"
    atlas = site / "theory/PHYSICAL_REGIME_CORRESPONDENCES/index.html"
    acquired = site / "theory/nodal/NATIVE_ACQUIRED_RESPONSE/index.html"
    assert {ontology, program, native, atlas, acquired} <= pages.keys()
    assert {"native-acquired-response", "native-response-finite-budget", "native-source-entry-admission"} <= pages[acquired].ids
    assert {"matter-emergence-hypothesis", "generative-bound-organization", "historical-intuitions-and-current-obligations"} <= pages[ontology].ids
    assert {"research-objective", "research-current-question", "foundational-pillars"} <= pages[program].ids
    assert {"native-dynamic-acquisition", "native-capacity-selection", "native-causal-access"} <= pages[native].ids
    assert "native-access-literature-result" in pages[atlas].ids
    assert any(urlsplit(raw).fragment == "matter-emergence-hypothesis" and "EMERGENT_ONTOLOGY" in urlsplit(raw).path for raw in pages[program].links)
    failures, count = [], 0
    for path, page in pages.items():
        for raw in page.links:
            link = urlsplit(raw)
            if link.scheme or link.netloc or link.path.startswith("/"):
                continue
            target = Path(os.path.normpath(path.parent / unquote(link.path))) if link.path else path
            if target not in files and target / "index.html" in files:
                target = target / "index.html"
            if not target.is_relative_to(site):
                continue
            if target not in files:
                failures.append({"source": path.relative_to(site).as_posix(), "link": raw, "error": "missing target"})
            elif link.fragment and target in pages:
                count += 1
                if unquote(link.fragment) not in pages[target].ids:
                    failures.append({"source": path.relative_to(site).as_posix(), "link": raw, "error": "missing rendered anchor"})
    write_json_once(OUT / "rendered-links.json", {"pages": len(pages), "local_fragment_links": count, "failures": failures})
    print({"pages": len(pages), "local_fragment_links": count, "failures": len(failures)})
    assert not failures


if __name__ == "__main__":
    main()
