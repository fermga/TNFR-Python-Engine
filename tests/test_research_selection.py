"""Exercise collection and the producer-fixture boundary in a disposable project."""

from pathlib import Path
import subprocess
import sys

import pytest

TESTS = Path(__file__).resolve().parent


@pytest.mark.parametrize("have_record", [False, True])
@pytest.mark.parametrize("opt_in", [False, True])
def test_scientific_fixture_isolation(
    tmp_path, have_record, opt_in, source_tree_environment
):
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "conftest.py").write_bytes((TESTS / "conftest.py").read_bytes())
    (tests / "consumed_trajectories.txt").write_text(
        "tests/test_science.py::test_consumed\n", encoding="utf8"
    )
    if have_record:
        (tmp_path / "record").touch()
    (tests / "test_science.py").write_text(
        """from pathlib import Path
import pytest

@pytest.fixture
def observed(request):
    with Path("events").open("a") as stream:
        print(request.node.originalname, file=stream)

@pytest.mark.admitted_research
@pytest.mark.parametrize("arm", [0, 1])
def test_consumed(observed, arm):
    pytest.fail("consumed producer reached")

@pytest.mark.admitted_research
def test_new(observed):
    pass

def test_routine(observed):
    pass
""",
        encoding="utf8",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            "-q",
            *(["--run-admitted-research"] if opt_in else []),
        ],
        cwd=tmp_path,
        env=source_tree_environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "events").read_text().splitlines() == (
        ["test_new", "test_routine"] if opt_in else ["test_routine"]
    )
