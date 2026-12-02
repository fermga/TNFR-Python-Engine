"""Associate the bounded historical reading; does not approve a new theorem."""
from pathlib import Path
from tnfr.utils.io import json_loads
from tnfr.research.artifact_io import file_receipt, write_json_once

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
receipt = lambda path: file_receipt(path, label=path.relative_to(ROOT).as_posix())
provenance = json_loads((OUT / "historical-provenance.json").read_bytes())
write_json_once(OUT / "source-review.json", {
    "reviewer": "/root/joint_review_controls",
    "review_kind": "Bounded historical source reading and documentary interpretation, not independent validation of a scientific theorem or of the reviewer's proposed wording.",
    "manuscript": provenance["manuscript"], "immutable_copy": provenance["immutable_copy"],
    "pages": provenance["pages"], "selected_text_pages": provenance["selected_text_pages"],
    "extraction_method": provenance["extraction_method"],
    "inspection_archive": provenance["inspection_archive"],
    "archived_extraction_member": provenance["archived_extraction_member"],
    "provenance": receipt(OUT / "historical-provenance.json"),
    "reviewed_text": provenance["selected_pages"],
    "historical_review": receipt(OUT / "historical-review.md"),
    "detailed_notes": receipt(OUT / "historical-source-notes.md"),
    "suggested_ontology_wording": receipt(OUT / "ontology-historical-suggestion.md"),
    "contribution_disclosure": "The reviewer authored the historical summaries and the optional 15-line ontology suggestion. Root must review or revise that suggestion before any canonical application; this receipt is source provenance and interpretation, not an independent approval of its own wording.",
    "source_and_current_claims_distinguished": True,
    "obsolete_source_instructions_adopted": False,
    "new_scientific_evaluations": 0, "new_trajectories": 0,
    "historical_producer_replays": 0, "maintained_files_changed": 0,
})
print(receipt(OUT / "source-review.json"))
