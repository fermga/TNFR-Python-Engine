#!/usr/bin/env python3
"""Attach built files to an existing GitHub release without overwriting.

    python scripts/attach_release_assets.py --tag v0.0.5 --repo owner/name \
        [--checksums SHA256SUMS] FILE...

Every file is attached under its own name. An asset that already exists must
match by size and SHA-256, or the run fails; nothing is replaced. With
``--checksums`` the named file is written first, in ``sha256sum`` format over
the given files, and attached with them. Standard library only: the requests
go through the ``gh`` client of the runner. Matching bytes say nothing about
who built a file or what it contains.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from urllib.parse import quote

Runner = Callable[[Sequence[str]], str]
_REPOSITORY = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")


def _gh(arguments: Sequence[str]) -> str:
    completed = subprocess.run(
        ["gh", *arguments], check=True, capture_output=True, text=True
    )
    return completed.stdout


def sha256_file(path: Path) -> str:
    """Hash a file in bounded reads."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _admit_files(files: Sequence[Path]) -> tuple[Path, ...]:
    admitted = tuple(Path(item) for item in files)
    if not admitted:
        raise ValueError("no file to attach")
    for path in admitted:
        if not path.is_file():
            raise ValueError(f"not a file: {path}")
    names = [path.name for path in admitted]
    if len(set(names)) != len(names):
        raise ValueError("two files would share one asset name")
    return admitted


def write_checksums(target: Path, files: Sequence[Path]) -> None:
    """Write ``<sha256>  <name>`` lines, ordered by name, for the given files."""
    admitted = _admit_files(files)
    if target.name in {path.name for path in admitted}:
        raise ValueError("the checksum file cannot list itself")
    lines = [
        f"{sha256_file(path)}  {path.name}\n"
        for path in sorted(admitted, key=lambda item: item.name)
    ]
    target.write_bytes("".join(lines).encode("utf-8"))


def attach(
    tag: str, repository: str, files: Sequence[Path], *, run: Runner | None = None
) -> tuple[str, ...]:
    """Verify assets that exist, upload the missing ones and return their names."""
    if not isinstance(tag, str) or not tag or tag != tag.strip():
        raise ValueError("a release tag is required")
    if not isinstance(repository, str) or _REPOSITORY.fullmatch(repository) is None:
        raise ValueError("the repository must be written as owner/name")
    admitted = _admit_files(files)
    if run is None:
        run = _gh
    release = json.loads(
        run(["api", f"repos/{repository}/releases/tags/{quote(tag, safe='')}"])
    )
    existing = {asset["name"]: asset for asset in release["assets"]}
    missing = []
    for path in admitted:
        asset = existing.get(path.name)
        if asset is None:
            missing.append(path)
            continue
        recorded = asset.get("digest")
        if recorded is None:
            # Older releases carry no digest: compare the published bytes.
            with tempfile.TemporaryDirectory(prefix="tnfr-release-asset-") as folder:
                run(
                    [
                        "release",
                        "download",
                        tag,
                        "--repo",
                        repository,
                        "--pattern",
                        path.name,
                        "--dir",
                        folder,
                    ]
                )
                recorded = "sha256:" + sha256_file(Path(folder) / path.name)
        expected = "sha256:" + sha256_file(path)
        if asset["size"] != path.stat().st_size or recorded != expected:
            raise ValueError(f"existing release asset differs: {path.name}")
    if missing:
        run(["release", "upload", tag, *map(str, missing), "--repo", repository])
    return tuple(path.name for path in missing)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tag", required=True)
    parser.add_argument("--repo", required=True, help="owner/name")
    parser.add_argument(
        "--checksums", type=Path, help="write this sha256sum file and attach it"
    )
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args(argv)
    try:
        files = list(args.files)
        if args.checksums is not None:
            write_checksums(args.checksums, files)
            files.append(args.checksums)
        uploaded = attach(args.tag, args.repo, files)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"Release assets not attached: {exc}", file=sys.stderr)
        return 1
    for path in files:
        state = "uploaded" if path.name in uploaded else "already present, verified"
        print(f"{path.name}: {state}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
