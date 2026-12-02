"""Bind a bounded reading of existing manuscript text; no scientific evaluation."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
from tnfr.utils.io import json_loads
from tnfr.research.artifact_io import file_receipt, write_json_once

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
OLD = ROOT / "artifacts/electromagnetic-emergence-audit-20261026"
review = json_loads((OLD / "source-review.json").read_bytes())
expected = "5ba0f4a2da2d01e550e7004c3c09c6927e6620826052df84cd28babbcbd34fc3"
for item in (review["manuscript"], review["immutable_copy"], review["inspection_archive"]):
    path = Path(item["path"])
    if not path.is_absolute():
        path = ROOT / path
    assert file_receipt(path, label=item["path"]) == item
assert review["manuscript"]["sha256"] == review["immutable_copy"]["sha256"] == expected
text_item = next(item for item in review["inspection_members"] if item["path"].endswith("TNFR-layout.txt"))
with ZipFile(OLD / "manuscript-inspection.zip") as archive:
    extracted = archive.read(text_item["path"])
assert len(extracted) == text_item["bytes"] and sha256(extracted).hexdigest() == text_item["sha256"]
pages = extracted.decode("utf-8").split("\f")
assert len(pages) == 379 and not pages[-1].strip() and review["pages"] == 378
selected = (12, 16, 26, 86, 87, 113, 125, 219, 220, 221, 228)
with (OUT / "historical-selected-pages.txt").open("x", encoding="utf-8", newline="\n") as stream:
    for number in selected:
        text = pages[number - 1].replace("\r\r\n", "\n").replace("\r\n", "\n").replace("\r", "\n")
        stream.write("=== PDF page " + str(number) + " ===\n" + text + "\n")
receipt = lambda path: file_receipt(path, label=path.relative_to(ROOT).as_posix())
write_json_once(OUT / "historical-provenance.json", {
    "manuscript": review["manuscript"], "immutable_copy": review["immutable_copy"],
    "prior_source_review": receipt(OLD / "source-review.json"),
    "inspection_archive": review["inspection_archive"], "archived_extraction_member": text_item,
    "pages": 378, "selected_text_pages": list(selected),
    "page_reference_rule": "Physical PDF page number; printed labels agree in inspected text. The extraction contains form-feed page boundaries and a trailing empty segment.",
    "extraction_method": "Reuse the SHA-bound 2026-10-26 pdftotext -layout extraction; selected-page copy normalizes line endings only.",
    "selected_pages": receipt(OUT / "historical-selected-pages.txt"),
    "notes": receipt(OUT / "historical-source-notes.md"),
    "layout_or_figures_rerendered": False,
    "obsolete_source_instructions_adopted": False,
    "new_scientific_evaluations": 0, "historical_producer_replays": 0,
    "maintained_files_changed": 0,
})
print(receipt(OUT / "historical-provenance.json"))
