"""Name archived sources that a working tree no longer reproduces.

``working_source_drift`` compares already admitted archive members with a
working tree modulo CRLF/LF and names the differences. It reads bytes only:
it restores no source revision, imports no archived module and certifies no
runtime. Replaying a freeze needs an adapter declared for that freeze schema,
not guessed field semantics.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from .artifact_io import read_bytes_bounded, validate_artifact_path

_ARCHIVE_LIMIT = 128 * 1024**2


def _local_path(root: Path, name: str) -> Path:
    name = validate_artifact_path(name)
    target = root / name
    for parent in (target, *target.parents):
        if parent == root:
            break
        if parent.is_symlink() or parent.resolve() != parent:
            raise ValueError(f"redirected artifact path: {name}")
    if not target.resolve().is_relative_to(root):
        raise ValueError(f"artifact escapes repository: {name}")
    return target


def _normalized(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n")


def working_source_drift(
    root: str | Path, members: Mapping[str, bytes]
) -> tuple[str, ...]:
    """Name archived sources that the working tree no longer reproduces.

    Bytes are compared after CRLF/LF normalization, so the answer does not
    depend on checkout line-ending conversion. A missing working file counts
    as drift. No other whitespace or code equivalence is admitted, and the
    archived bytes and their digests are left untouched.

    An empty result associates text only: it neither restores the archive nor
    certifies a runtime. A nonempty result does not invalidate retained
    records; a continuation that executes the drifted source re-establishes
    the consumed behavior with its own controls and reports this drift.
    """
    base = Path(root).resolve(strict=True)
    drift = []
    for name in sorted(members):
        archived = members[name]
        if not isinstance(archived, bytes):
            raise TypeError("archived source members must be bytes")
        path = _local_path(base, name)
        if not path.is_file() or _normalized(
            read_bytes_bounded(path, max_bytes=_ARCHIVE_LIMIT)
        ) != _normalized(archived):
            drift.append(name)
    return tuple(drift)
