"""Release assets are verified or uploaded, never replaced.

A recording stand-in answers for the ``gh`` client: no network request, no
release and no repository is touched.
"""

import hashlib
import json
from pathlib import Path

import pytest

from scripts import attach_release_assets as assets


class _Release:
    """Answer the three requests the tool makes and remember them."""

    def __init__(self, published=None, *, with_digest=True):
        self.published = dict(published or {})
        self.with_digest = with_digest
        self.calls = []

    def __call__(self, arguments):
        self.calls.append(list(arguments))
        if arguments[0] == "api":
            return json.dumps(
                {
                    "assets": [
                        {
                            "name": name,
                            "size": len(data),
                            **(
                                {"digest": "sha256:" + hashlib.sha256(data).hexdigest()}
                                if self.with_digest
                                else {}
                            ),
                        }
                        for name, data in self.published.items()
                    ]
                }
            )
        if arguments[:2] == ["release", "download"]:
            name = arguments[arguments.index("--pattern") + 1]
            folder = Path(arguments[arguments.index("--dir") + 1])
            (folder / name).write_bytes(self.published[name])
            return ""
        if arguments[:2] == ["release", "upload"]:
            for item in arguments[3 : arguments.index("--repo")]:
                self.published[Path(item).name] = Path(item).read_bytes()
            return ""
        raise AssertionError(f"unexpected request: {arguments}")

    def uploads(self):
        return [call for call in self.calls if call[:2] == ["release", "upload"]]


@pytest.fixture
def built(tmp_path):
    files = {
        "tnfr-9.9.9-py3-none-any.whl": b"wheel bytes",
        "tnfr-9.9.9.tar.gz": b"source bytes",
        "TNFR-9.9.9-light-development.zip": b"bundle bytes" * 50,
    }
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    return tmp_path, files


def test_missing_assets_are_uploaded_once_and_existing_ones_only_verified(built):
    folder, files = built
    wheel, source, bundle = (folder / name for name in files)
    release = _Release({wheel.name: files[wheel.name]})

    uploaded = assets.attach(
        "v9.9.9", "owner/name", [wheel, source, bundle], run=release
    )

    assert uploaded == (source.name, bundle.name)
    assert release.calls[0] == ["api", "repos/owner/name/releases/tags/v9.9.9"]
    assert release.uploads() == [
        [
            "release",
            "upload",
            "v9.9.9",
            str(source),
            str(bundle),
            "--repo",
            "owner/name",
        ]
    ]
    assert release.published == files
    # A second run finds everything in place and uploads nothing.
    again = _Release(files)
    assert (
        assets.attach("v9.9.9", "owner/name", [wheel, source, bundle], run=again) == ()
    )
    assert again.uploads() == []


@pytest.mark.parametrize("with_digest", (True, False), ids=("digest", "download"))
@pytest.mark.parametrize("change", ("content", "size"))
def test_a_differing_published_asset_stops_the_run_without_uploading(
    built, with_digest, change
):
    folder, files = built
    wheel, source, _ = (folder / name for name in files)
    other = b"WHEEL BYTES" if change == "content" else b"a longer wheel payload"
    release = _Release({wheel.name: other}, with_digest=with_digest)

    with pytest.raises(ValueError, match="existing release asset differs"):
        assets.attach("v9.9.9", "owner/name", [source, wheel], run=release)

    assert release.uploads() == []
    assert release.published == {wheel.name: other}
    downloads = [call for call in release.calls if call[:2] == ["release", "download"]]
    assert len(downloads) == (0 if with_digest else 1)


def test_an_asset_without_a_recorded_digest_is_compared_by_its_bytes(built):
    folder, files = built
    wheel = folder / "tnfr-9.9.9-py3-none-any.whl"
    release = _Release({wheel.name: files[wheel.name]}, with_digest=False)
    assert assets.attach("v9.9.9", "owner/name", [wheel], run=release) == ()
    assert [call[0] for call in release.calls] == ["api", "release"]
    assert release.calls[1][:2] == ["release", "download"]


def test_checksum_file_lists_each_file_once_in_name_order(built):
    folder, files = built
    target = folder / "SHA256SUMS"
    assets.write_checksums(target, [folder / name for name in files])

    lines = target.read_bytes().decode("ascii").splitlines(keepends=True)
    assert all(line.endswith("\n") and not line.endswith("\r\n") for line in lines)
    assert [line.rstrip("\n").split("  ") for line in lines] == [
        [hashlib.sha256(files[name]).hexdigest(), name] for name in sorted(files)
    ]
    with pytest.raises(ValueError, match="cannot list itself"):
        assets.write_checksums(target, [target, folder / "tnfr-9.9.9.tar.gz"])


def test_tags_with_special_characters_are_quoted_in_the_request(built):
    folder, files = built
    release = _Release()
    assets.attach(
        "v9.9.9+local/x", "owner/name", [folder / "tnfr-9.9.9.tar.gz"], run=release
    )
    assert release.calls[0] == [
        "api",
        "repos/owner/name/releases/tags/v9.9.9%2Blocal%2Fx",
    ]


@pytest.mark.parametrize(
    "tag,repository,names",
    (
        ("", "owner/name", ("tnfr-9.9.9.tar.gz",)),
        (" v9.9.9", "owner/name", ("tnfr-9.9.9.tar.gz",)),
        ("v9.9.9", "owner", ("tnfr-9.9.9.tar.gz",)),
        ("v9.9.9", "owner/name/extra", ("tnfr-9.9.9.tar.gz",)),
        ("v9.9.9", "owner/name", ()),
        ("v9.9.9", "owner/name", ("absent.whl",)),
        ("v9.9.9", "owner/name", ("tnfr-9.9.9.tar.gz", "copy/tnfr-9.9.9.tar.gz")),
    ),
    ids=(
        "empty-tag",
        "padded-tag",
        "no-owner",
        "extra-segment",
        "no-file",
        "absent-file",
        "shared-name",
    ),
)
def test_invalid_requests_are_rejected_before_any_request(
    built, tag, repository, names
):
    folder, files = built
    (folder / "copy").mkdir()
    (folder / "copy" / "tnfr-9.9.9.tar.gz").write_bytes(b"another build")
    release = _Release()
    with pytest.raises(ValueError):
        assets.attach(tag, repository, [folder / name for name in names], run=release)
    assert release.calls == []


def test_command_line_writes_checksums_and_reports_each_file(
    built, monkeypatch, capsys
):
    folder, files = built
    release = _Release()
    monkeypatch.setattr(assets, "_gh", release)
    wheel, source, bundle = (folder / name for name in files)
    sums = folder / "SHA256SUMS"

    def run(*extra):
        return assets.main(
            [
                "--tag",
                "v9.9.9",
                "--repo",
                "owner/name",
                "--checksums",
                str(sums),
                *extra,
            ]
        )

    assert run(str(wheel), str(source), str(bundle)) == 0
    report = capsys.readouterr().out
    assert report.count("uploaded") == 4 and "SHA256SUMS: uploaded" in report
    assert set(release.published) == {*files, "SHA256SUMS"}
    assert release.published["SHA256SUMS"] == sums.read_bytes()

    release.published[wheel.name] = b"tampered"
    assert run(str(wheel), str(source), str(bundle)) == 1
    assert "existing release asset differs" in capsys.readouterr().err
