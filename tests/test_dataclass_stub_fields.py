"""Check dataclass constructor fields against their maintained typing stubs."""

import ast
from pathlib import Path


def _field_signatures(source):
    fields = {}
    explicit = set()
    for cls in ast.walk(ast.parse(source)):
        if not isinstance(cls, ast.ClassDef):
            continue
        decorators = [
            d.func if isinstance(d, ast.Call) else d for d in cls.decorator_list
        ]
        if not any(isinstance(d, ast.Name) and d.id == "dataclass" for d in decorators):
            continue
        for member in cls.body:
            if not isinstance(member, ast.AnnAssign) or not isinstance(
                member.target, ast.Name
            ):
                continue
            value = member.value
            name = (cls.name, member.target.id)
            if (
                isinstance(value, ast.Call)
                and isinstance(value.func, ast.Name)
                and value.func.id == "field"
            ):
                assert not value.args, f"{name}: dataclasses.field is keyword-only"
                options = {kw.arg: kw.value for kw in value.keywords}
                # Bare "= ..." can mark an ordinary stub default. Passing it
                # to field(default=...) instead makes Ellipsis the field value.
                if "default" in options and isinstance(
                    options["default"], ast.Constant
                ):
                    assert options["default"].value is not Ellipsis, name
                explicit.add(name)
                fields[name] = (
                    ast.literal_eval(options["init"]) if "init" in options else True,
                    bool({"default", "default_factory"}.intersection(options)),
                    (
                        ast.literal_eval(options["kw_only"])
                        if "kw_only" in options
                        else None
                    ),
                )
            else:
                fields[name] = (True, value is not None, None)
    return fields, explicit


def test_stub_dataclass_fields_preserve_constructor_arguments():
    package = Path(__file__).resolve().parents[1] / "src" / "tnfr"
    for stub in package.rglob("*.pyi"):
        stub_source = stub.read_bytes()
        if b"dataclasses import" not in stub_source or b"field(" not in stub_source:
            continue
        implementation, source_fields = _field_signatures(
            stub.with_suffix(".py").read_bytes()
        )
        declared, stub_fields = _field_signatures(stub_source)
        for field in (
            (source_fields | stub_fields) & declared.keys() & implementation.keys()
        ):
            assert declared[field] == implementation[field], (stub.name, field)
