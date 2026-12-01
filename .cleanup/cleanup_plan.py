"""Recompute the second-cleanup plan from the working tree (session tool, not for the repo).

Usage: python cleanup_plan.py [--write]
Prints a summary; --write stores plan.json next to this file.
"""

import ast
import collections
import json
import os
import pathlib
import re
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = pathlib.Path.cwd()

KEEP_CHAPTERS = """CONCEPTUAL_CORE FUNDAMENTAL_THEORY NODAL_PARAMETER_FOUNDATIONS GLOSSARY EMERGENT_ONTOLOGY
TNFR_SCALE_GEOMETRY_AND_BRIDGE STRUCTURAL_OPERATORS OPERATOR_MECHANISMS OPERATOR_EXPRESSIVITY
COUPLING_COMPOSITION REMESH_STRUCTURE_AND_MEMORY NUL_SYNTHESIS UNIFIED_GRAMMAR_RULES
DIAGNOSTIC_AND_GRAMMAR_SCOPE MINIMAL_STRUCTURAL_DEGREES COHERENCE_OBSERVATION_FOUNDATIONS
STRUCTURAL_CONSERVATION_THEOREM STRUCTURAL_STABILITY_AND_DYNAMICS EXTENDED_FIELDS_AND_DERIVED_QUANTITIES
TNFR_DIFFUSION_STABILITY_THEOREM TNFR_DIRECTED_NONNORMAL_DYNAMICS DERIVED_EPI_MEMORY
CAPACITY_LOCALIZATION_BALANCE CYCLE_SUPPORT_DYNAMICS CYCLE_MEMORY_RELAXATION FORCED_SUPPORT_BALANCE
REMESH_INFINITY_DERIVATION NATIVE_OPERATOR_DYNAMICS EMISSION_EPISODES NATIVE_COLLECTIVE_CALCULUS
NATIVE_AGGREGATE_OPERATORS THOL_PRESSURE_FEEDBACK THOL_BIRTH_AND_TRANSPORT THEORY_TO_EXECUTION
BIBLIOGRAPHIC_METHODS
nodal/NATIVE_FOUNDATIONAL_ACCOUNT nodal/NATIVE_ACQUIRED_RESPONSE nodal/RELATION_FOUNDATIONS
nodal/PRESSURE_CONSTITUTIVE_SCOPE nodal/JOINT_PARAMETER_RESPONSE nodal/OPERATOR_PULSE_CLOSURE
nodal/RELATIONAL_SUPPORT_EVENTS nodal/INHERITED_FORM_DYNAMICS nodal/PHASE_FORM_EXCHANGE
nodal/PRIMITIVE_PHASE_CLOSURE nodal/DERIVED_FORM_PHASE nodal/RELATIONAL_EXCHANGE_ADMISSION
nodal/RELATIONAL_RESPONSE_IDENTIFICATION nodal/RELATIONAL_RECOVERY_AND_INTERACTION
nodal/RELATIONAL_DOMAIN_AND_CAPTURE nodal/RELATIONAL_FORMATION_CONTROLS nodal/RELATIONAL_PATTERN_COMPOSITION
nodal/RELATIONAL_EFFECTIVE_CONNECTIONS nodal/RELATIONAL_NATIVE_FORMATION nodal/RELATIONAL_PATTERN_MEMORY
nodal/RELATIONAL_MEDIATOR_DYNAMICS nodal/RELATIONAL_PHASE_MEMORY
nodal/FORCED_SOURCE_AND_CLOCK nodal/FORCED_PHASE_LOCKING nodal/FORCED_WINDING_AND_WRITERS""".split()

AUX = re.compile(
    r"^tnfr\.(riemann|factorization|primality|_optional_apps)(\.|$)"
    r"|^tnfr\.physics\._?(relational_sine|sine|organized|mixed|c\d|localized|variational|gauge)"
    r"|^tnfr\.physics\.phase_cycle_geometry$"
)
PERFORMANCE_INSTRUMENTS = {
    "benchmarks/graph_fixtures.py",
    "benchmarks/nodal_lookup_scaling.py",
    "benchmarks/stable_node_offset_scaling.py",
}
# Instruments whose subject is outside the kept scope even when a test still loads them.
OUT_OF_SCOPE_INSTRUMENT = re.compile(
    r"arithmetic|riemann|paley|padic|prime|zeta|crt_|residue|trace_collision|bell_|cosmolog|particle|musical"
    r"|genesis|wave_|generation_count|commutant|missing_piece|inverse_spectrum|interface|phase_gate|emergent_"
    r"|winding_persistence|child_coupling|pytorch|empirical_confrontation|self_optimization"
)
OUT_OF_SCOPE_DIRS = (
    "examples/03_riemann_zeta/",
    "examples/04_riemann_L_twisted/",
    "examples/05_type_hygiene/",
    "examples/07_number_theory/",
    "examples/10_applications/",
)
ALIAS_TARGETS = {
    "theory/PHYSICAL_REGIME_CORRESPONDENCES.md",
    "theory/nodal/SINE_COLLECTIVE_PRESSURE_HANDOFF.md",
    "theory/nodal/SINE_CONSTITUTIVE_INFORMATION.md",
    "theory/nodal/SINE_PRESSURE_COMPLETION.md",
}
NEVER_TOUCH = {
    "theory/nodal/NATIVE_FOUNDATIONAL_ACCOUNT.md",
    "theory/research_prerequisites.json",
    "theory/COUPLING_COMPOSITION.md",
    "src/tnfr/research/resonance_coupling.py",
    "tests/operators/_triangle_joint_repair_rule.py",
    "tests/operators/test_acquired_triangle_joint_repair.py",
    "tests/operators/test_triangle_joint_repair_evidence.py",
}
PUBLIC = re.compile(r"^tnfr(\.__main__|\.sdk(\..*)?|\.cli(\..*)?)?$")
LINK = re.compile(r"\]\(([^)\s]+)\)")


def git_files(*patterns):
    out = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", *patterns],
        capture_output=True,
        check=True,
    ).stdout.decode()
    return [f for f in out.split("\0") if f and os.path.isfile(f)]


def module_name(path):
    parts = list(pathlib.PurePosixPath(path).parts)
    if parts[0] == "src":
        parts = parts[1:]
    parts[-1] = parts[-1][:-3]
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def import_graph():
    files = git_files("*.py")
    modules = {module_name(f): f for f in files}

    def resolve(name):
        parts = name.split(".")
        while parts:
            candidate = ".".join(parts)
            if candidate in modules:
                return candidate
            parts.pop()
        return None

    graph = {}
    for module, path in modules.items():
        try:
            tree = ast.parse(open(path, encoding="utf-8").read())
        except SyntaxError:
            graph[module] = []
            continue
        package = module if path.endswith("__init__.py") else module.rpartition(".")[0]
        found = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    up = package.split(".") if package else []
                    if node.level > 1:
                        up = up[: len(up) - (node.level - 1)]
                    base = ".".join([*up, base] if base else up)
                found.add(base)
                found.update(f"{base}.{alias.name}" for alias in node.names)
        resolved = set()
        for name in found:
            target = resolve(name)
            if target and target != module:
                resolved.add(target)
                parent = target
                while "." in parent:
                    parent = parent.rpartition(".")[0]
                    if parent in modules and parent != module:
                        resolved.add(parent)
        graph[module] = sorted(resolved)
    return modules, graph


def links(source, text):
    out = set()
    for raw in LINK.findall(text):
        if "://" in raw or raw.startswith("#"):
            continue
        out.add(os.path.normpath(os.path.join(os.path.dirname(source), raw.split("#")[0])).replace("\\", "/"))
    return out


def main():
    modules, graph = import_graph()
    p2m = {v: k for k, v in modules.items()}
    catalog = json.load(open("theory/research_catalog.json", encoding="utf-8"))
    all_ch = {c["path"] for c in catalog["chapters"]}
    keep_ch = {f"theory/{n}.md" for n in KEEP_CHAPTERS} & all_ch | {f"theory/{n}.md" for n in KEEP_CHAPTERS if os.path.isfile(f"theory/{n}.md")}
    retire_ch = all_ch - keep_ch

    seed_files = set()
    execution_map = "theory/THEORY_TO_EXECUTION.md"
    for line in open(execution_map, encoding="utf-8").read().split("\n"):
        if not line.startswith("|"):
            continue
        targets = links(execution_map, line)
        chapters = {t for t in targets if t in all_ch}
        if chapters and not chapters & keep_ch:
            continue
        if "research/archive/" in line:
            continue
        seed_files |= {t for t in targets if t.endswith(".py")}
    pinned = "theory/nodal/NATIVE_FOUNDATIONAL_ACCOUNT.md"
    seed_files |= {t for t in links(pinned, open(pinned, encoding="utf-8").read()) if t.endswith(".py")}
    index_docs = {"theory/THEORY_TO_EXECUTION.md", "theory/GLOSSARY.md", "theory/BIBLIOGRAPHIC_METHODS.md"}
    chapter_links = collections.defaultdict(set)  # target file -> kept non-index chapters linking it
    for chapter in sorted(keep_ch - index_docs):
        for target in links(chapter, open(chapter, encoding="utf-8").read()):
            chapter_links[target].add(chapter)
    seed_files |= {t for t in chapter_links if t.endswith(".py")}
    seed_src = {p2m[f] for f in seed_files if f in p2m and f.startswith("src/")}

    all_src = {m for m in modules if modules[m].startswith("src/")}
    importers = collections.defaultdict(set)
    for module, deps in graph.items():
        for dep in deps:
            importers[dep].add(module)
    # Everything that depends on an auxiliary-law module is tainted with it.
    tainted, stack = set(), [m for m in modules if AUX.match(m)]
    while stack:
        module = stack.pop()
        if module in tainted:
            continue
        tainted.add(module)
        stack.extend(importers[module])
    public_roots = {m for m in all_src if PUBLIC.match(m)}
    line_tests = {m for m in modules if modules[m].startswith(("tests/operators/", "scripts/")) and m not in tainted}
    roots = public_roots | {m for m in seed_src if m not in tainted} | line_tests
    seen, stack, violations = set(), list(roots), collections.defaultdict(set)
    while stack:
        module = stack.pop()
        if module in seen or module not in graph:
            continue
        seen.add(module)
        for dep in graph[module]:
            if dep in tainted:
                violations[module].add(dep)
            else:
                stack.append(dep)
    src_keep = {m for m in seen if m in all_src}
    src_retire = all_src - src_keep

    other = {m for m in modules if m not in all_src and not modules[m].startswith(".cleanup/")}
    bad = {m for m in other if m in tainted}

    def deps_ok(module):
        return module not in tainted and not any(d in src_retire or d in tainted for d in graph[module])

    # Instruments (benchmarks, examples): keep when a kept chapter mentions the file, or when a
    # kept test uses it and no retired chapter owns it. Foundations examples and the engine
    # performance instruments always stay. applications/ is retired as a whole.
    kept_text = [open(c, encoding="utf-8").read() for c in sorted(keep_ch - index_docs)]
    kept_rows = []
    for line in open(execution_map, encoding="utf-8").read().split("\n"):
        if line.startswith("|"):
            chapters = {t for t in links(execution_map, line) if t in all_ch}
            if not chapters or chapters & keep_ch:
                kept_rows.append(line)
    kept_text.append("\n".join(kept_rows))
    retired_owner = set()
    for chapter in sorted(retire_ch):
        retired_owner |= links(chapter, open(chapter, encoding="utf-8").read())
    tests0 = {m for m in other if modules[m].startswith("tests/") and deps_ok(m)}
    tests_text = {m: open(modules[m], encoding="utf-8").read() for m in tests0}
    instrument_dirs = ("benchmarks/", "examples/")
    for module in sorted(other):
        path = modules[module]
        if path.startswith("applications/"):
            bad.add(module)
            continue
        if not path.startswith(instrument_dirs) or path.endswith("__init__.py"):
            continue
        name = os.path.basename(path)
        if not deps_ok(module) or path.startswith(OUT_OF_SCOPE_DIRS) or OUT_OF_SCOPE_INSTRUMENT.search(name):
            bad.add(module)
            continue
        if path.startswith("examples/01_foundations/") or path in PERFORMANCE_INSTRUMENTS:
            continue
        mentioned = any(name in text for text in kept_text)
        tested = any(module in graph[t] or name in tests_text[t] for t in tests0)
        if mentioned or (tested and path not in retired_owner):
            continue
        bad.add(module)
    # a helper imported by a kept instrument stays with it
    helper_changed = True
    while helper_changed:
        helper_changed = False
        for module in sorted(other - bad):
            if not modules[module].startswith(instrument_dirs):
                continue
            for dep in graph[module]:
                if dep in bad and dep in other and modules[dep].startswith(instrument_dirs) and deps_ok(dep):
                    bad.discard(dep)
                    helper_changed = True

    changed = True
    while changed:
        changed = False
        for module in other - bad:
            if any(dep in src_retire or dep in bad for dep in graph[module]):
                bad.add(module)
                changed = True

    def is_test_helper(path):
        name = os.path.basename(path)
        return path.startswith("tests/") and not name.startswith("test_") and name not in ("conftest.py", "__init__.py")

    helper_changed = True
    while helper_changed:
        helper_changed = False
        used = {dep for module in other - bad for dep in graph[module]}
        for module in sorted(other - bad):
            if is_test_helper(modules[module]) and module not in used:
                bad.add(module)
                helper_changed = True

    retired_instruments = {os.path.basename(modules[m]) for m in bad if modules[m].startswith(instrument_dirs)}
    path_bound = sorted(
        modules[t]
        for t in other - bad
        if modules[t].startswith("tests/") and any(name in open(modules[t], encoding="utf-8").read() for name in retired_instruments)
    )
    print("kept tests that mention a retired instrument by file name (review in A4):", len(path_bound))
    (HERE / "path_bound_tests.txt").write_text("\n".join(path_bound) + "\n", encoding="utf-8")

    def json_strings(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            for key, item in value.items():
                yield key
                yield from json_strings(item)
        elif isinstance(value, list):
            for item in value:
                yield from json_strings(item)

    retired_files = {modules[m] for m in src_retire | bad} | retire_ch
    prerequisites = json.load(open("theory/research_prerequisites.json", encoding="utf-8"))
    named = {s.replace("\\", "/") for s in json_strings(prerequisites) if os.path.isfile(s)}
    pinned_links = {t for t in links(pinned, open(pinned, encoding="utf-8").read()) if os.path.isfile(t)}
    guards = {
        "named by research_prerequisites.json": sorted(named & retired_files),
        "linked by the pinned account": sorted((pinned_links & retired_files) - ALIAS_TARGETS),
        "never-touch list": sorted(NEVER_TOUCH & retired_files),
        "retired conftest": sorted(f for f in retired_files if f.endswith("conftest.py")),
    }
    print("prerequisite record names", len(named), "files; pinned account links", len(pinned_links), "files")
    for label, found in guards.items():
        if found:
            print("  GUARD VIOLATION", label, found)

    def loc(module):
        return open(modules[module], "rb").read().count(b"\n")

    print("chapters keep", len(keep_ch), "retire", len(retire_ch))
    print("src keep", len(src_keep), sum(map(loc, src_keep)), "retire", len(src_retire), sum(map(loc, src_retire)))
    for module, deps in sorted(violations.items()):
        print("  VIOLATION", module, "->", sorted(deps))
    area = collections.defaultdict(lambda: [0, 0])
    for module in other:
        top = modules[module].split("/")[0]
        area[top][module in bad] += 1
    print("other python keep/retire by area:", {k: tuple(v) for k, v in sorted(area.items())})
    plan = dict(
        keep_chapters=sorted(keep_ch),
        retire_chapters=sorted(retire_ch),
        src_keep=sorted(modules[m] for m in src_keep),
        src_retire=sorted(modules[m] for m in src_retire),
        other_retire=sorted(modules[m] for m in bad),
        other_keep=sorted(modules[m] for m in other - bad),
    )
    if "--write" in sys.argv:
        (HERE / "plan.json").write_text(json.dumps(plan, indent=0), encoding="utf-8")
        print("written", HERE / "plan.json")


if __name__ == "__main__":
    main()
