"""Apply only the independently reviewed three-owner documentation change."""
from pathlib import Path
from hashlib import sha256
from tnfr.utils.io import json_loads
from tnfr.research.artifact_io import file_receipt, write_json_once

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
owners = {"chapter": "theory/nodal/NATIVE_ACQUIRED_RESPONSE.md", "program": "theory/RESEARCH_PROGRAM.md", "ontology": "theory/EMERGENT_ONTOLOGY.md"}
drafts = ("chapter-draft.md", "program-introduction.md", "program-decision.md", "ontology-insertion.md")


def receipt(path):
    return file_receipt(path, label=path.relative_to(ROOT).as_posix())


def draft(name):
    return (OUT / name).read_text(encoding="utf-8").replace("\n", "\r\n").encode()


baseline = json_loads((OUT / "baseline.json").read_bytes())
for name in owners.values():
    assert sha256((ROOT / name).read_bytes()).hexdigest() == baseline["source_sha256"][name]
for name in ("proof-review.json", "decision-review.json"):
    r = json_loads((OUT / name).read_bytes())
    assert r["verdict"] == "PASS" and r["independent"] is True and r["author"] != r["reviewer"]
    for item in r["reviewed_files"]:
        assert receipt(ROOT / item["path"]) == item
program = (ROOT / owners["program"]).read_bytes()
for start, end, name in ((b"## Continuation point:", b'<a id="foundational-pillars"></a>', drafts[1]), (b"The [native foundation account]", b'<a id="foundation-refactoring-plan">', drafts[2])):
    assert program.count(start) == 1 and program.count(end) == 1
    a = program.index(start)
    b = program.index(end, a)
    program = program[:a] + draft(name) + b"\r\n" + program[b:]
ontology = (ROOT / owners["ontology"]).read_bytes()
marker = b"The unifying target includes electromagnetic"
assert ontology.count(marker) == 1
i = ontology.index(marker)
ontology = ontology[:i] + draft(drafts[3]) + b"\r\n" + ontology[i:]
assert len(program) <= 96*1024
for key, data in (("chapter", draft(drafts[0])), ("program", program), ("ontology", ontology)):
    assert len(data.splitlines()) <= 4000
    (ROOT / owners[key]).write_bytes(data)
write_json_once(OUT / "applied-decision.json", {
    **{key: receipt(ROOT / path) for key, path in owners.items()},
    "drafts": [receipt(OUT / name) for name in drafts],
    "proof_review": receipt(OUT / "proof-review.json"),
    "decision_review": receipt(OUT / "decision-review.json"),
    "new_maintained_paths": [], "new_scientific_evaluations": 0,
})
print({"changed_owners": 3, "programme_bytes": len(program), "scientific_evaluations": 0})
