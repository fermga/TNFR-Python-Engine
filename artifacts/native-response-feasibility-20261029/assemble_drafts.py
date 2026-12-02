"""Prepare reviewable documentation drafts without changing maintained owners."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
chapter = (ROOT / "theory/nodal/NATIVE_ACQUIRED_RESPONSE.md").read_text(encoding="utf-8")
old = """has one exact symbolic cross-check. The acquired-state result is qualitative:
it proves finite choices and open source families, without numerical bounds
for amplitude, waiting time, readout duration or preparation tolerance.
It establishes neither physical identification nor an executed nonlinear
dynamic-capacity simulator."""
new = """has one exact symbolic cross-check. The acquired-state theorem in sections
4--5 is qualitative. The [local finite certificate](#native-response-finite-budget)
adds explicit amplitude, readout, full-state and reading-error budgets, with
an exact scalar audit. Finite entry of the actual acquisition sources into
those target domains remains unquantified. These results establish neither
physical identification nor an executed nonlinear dynamic-capacity simulator."""
assert chapter.count(old) == 1
chapter = chapter.replace(old, new)
old = """An executable finite certificate still needs numerical preparation tolerances,
waiting/readout times, amplitude, nonlinear remainder and observation-error
bounds for the actual full-state law. No such budgets, experiment or physical
property follow from the existence proof. Mathematical constants in (AR9)
come from the declared five-cycle phase geometry; their occurrence does not
establish a universal physical constant or symbolic ontology.
"""
new = """The existence proof alone supplies no numerical preparation or observation
budgets. Section 7 quantifies a local postacquisition contract separately;
finite source entry and a complete executed acquisition-to-response chain
remain open. Mathematical constants in (AR9) come from the declared five-cycle
phase geometry; their occurrence does not establish a universal physical
constant or symbolic ontology.
"""
assert chapter.count(old) == 1
chapter = chapter.replace(old, new)
chapter += "\n" + (OUT / "quantitative-section.md").read_text(encoding="utf-8")
(OUT / "chapter-draft.md").write_text(chapter, encoding="utf-8", newline="\n")
print({"draft_lines": len(chapter.splitlines()), "maintained_edits": 0})
