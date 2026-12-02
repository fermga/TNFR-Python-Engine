"""The About box follows the texts the checkout declares.

The repository host is a small in-memory model that applies the two client
requests the tool sends. No test contacts GitHub or edits the working tree.
"""

import json
import subprocess
from pathlib import Path

import pytest

from scripts import sync_repository_about as about

ROOT = Path(__file__).resolve().parents[2]
SITE = "https://example.org/docs/"
TEXT = "An engine for declared test objects: forms, clocks and events."
WORDS = ("TNFR", "Declared Test Objects", "self-organization")
TOPICS = ("tnfr", "declared-test-objects", "self-organization")
EDITABLE = {"--description", "--homepage", "--add-topic", "--remove-topic"}


class Repository:
    """Hold an About box and apply the edits that a client request names."""

    def __init__(self, description="", homepage="", topics=(), keeps_edits=True):
        self.description = description
        self.homepage = homepage
        self.topics = list(topics)
        self.keeps_edits = keeps_edits
        self.views = 0
        self.edits = []

    def __call__(self, arguments):
        arguments = list(arguments)
        if arguments[:2] == ["repo", "view"]:
            assert arguments[2:] == [
                "--json",
                "description,homepageUrl,repositoryTopics",
            ]
            self.views += 1
            return json.dumps(
                {
                    "description": self.description,
                    "homepageUrl": self.homepage,
                    # The host answers null, not an empty list, without topics.
                    "repositoryTopics": [{"name": name} for name in self.topics]
                    or None,
                }
            )
        assert arguments[:2] == ["repo", "edit"], arguments
        options = dict(zip(arguments[2::2], arguments[3::2]))
        assert options and len(arguments) == 2 + 2 * len(options), arguments
        assert set(options) <= EDITABLE, arguments
        self.edits.append(options)
        if not self.keeps_edits:
            return ""
        self.description = options.get("--description", self.description)
        self.homepage = options.get("--homepage", self.homepage)
        for name in filter(None, options.get("--remove-topic", "").split(",")):
            self.topics.remove(name)
        for name in filter(None, options.get("--add-topic", "").split(",")):
            assert name not in self.topics, name
            self.topics.append(name)
        return ""


def _project(root, *, description=TEXT, keywords=WORDS, site=SITE, extra=""):
    entries = "".join(f'  "{keyword}",\n' for keyword in keywords)
    (root / "pyproject.toml").write_text(
        "[project]\n"
        'name = "example"\n'
        f'description = "{description}"\n'
        f"keywords = [\n{entries}]\n"
        f"{extra}"
        "\n[project.urls]\n"
        'Homepage = "https://example.org/"\n'
        f'Documentation = "{site}"\n'
        "\n[tool.other]\n"
        'description = "A second table may describe something else."\n',
        encoding="utf-8",
    )
    return root


def test_the_checkout_declares_texts_that_the_host_admits():
    declared = about.declared(ROOT)
    keywords = about.project_keywords(ROOT)

    assert 0 < len(declared.description) <= 350
    assert "\n" not in declared.description
    assert declared.homepage.startswith("https://")
    # This project's keywords use letters, spaces and hyphens only, so the
    # plain replacement below must give the same topics as the tool's rule.
    assert declared.topics == tuple(
        keyword.lower().replace(" ", "-") for keyword in keywords
    )
    assert len(set(declared.topics)) == len(declared.topics) <= 20
    assert declared.topics[0] == "tnfr"


def test_the_readers_agree_with_the_standard_toml_parser():
    tomllib = pytest.importorskip("tomllib")
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    project = tomllib.loads(text)["project"]

    assert about.project_description(ROOT) == project["description"]
    assert list(about.project_keywords(ROOT)) == project["keywords"]
    assert about.project_homepage(ROOT) == project["urls"]["Documentation"]


@pytest.mark.parametrize(
    "keyword, expected",
    (
        ("TNFR", "tnfr"),
        ("Resonant Fractal Nature Theory", "resonant-fractal-nature-theory"),
        ("self-organization", "self-organization"),
        ("  C++ / R&D  ", "c-r-d"),
        ("3D lattices", "3d-lattices"),
        ("x" * 50, "x" * 50),
    ),
)
def test_a_keyword_is_written_as_a_lowercase_hyphenated_topic(keyword, expected):
    assert about.topic(keyword) == expected


@pytest.mark.parametrize("keyword", ("", "---", "x" * 51, "naïve models", None, 5))
def test_a_keyword_that_the_host_cannot_hold_is_rejected(keyword):
    with pytest.raises(ValueError, match="repository topic"):
        about.topic(keyword)


def test_comparison_reports_every_difference_and_changes_nothing(tmp_path):
    repository = Repository("Old text.", "https://old.example/", ("tnfr", "fractals"))
    lines = []

    matches = about.synchronize(
        _project(tmp_path), write=False, run=repository, report=lines.append
    )

    assert matches is False
    assert repository.edits == []
    assert lines == [
        f"description: 'Old text.' becomes {TEXT!r}",
        f"website: 'https://old.example/' becomes {SITE!r}",
        "topics to add: declared-test-objects, self-organization",
        "topics to remove: fractals",
    ]


def test_an_update_sends_only_what_differs_and_then_matches(tmp_path):
    repository = Repository(TEXT, "https://old.example/", ("fractals", "tnfr"))

    assert about.synchronize(
        _project(tmp_path), write=True, run=repository, report=lambda line: None
    )

    assert repository.edits == [
        {
            "--homepage": SITE,
            "--add-topic": "declared-test-objects,self-organization",
            "--remove-topic": "fractals",
        }
    ]
    assert repository.description == TEXT and repository.homepage == SITE
    assert sorted(repository.topics) == sorted(TOPICS)
    # A second run finds nothing to change and sends no request to edit.
    assert about.synchronize(tmp_path, write=True, run=repository)
    assert len(repository.edits) == 1


def test_a_matching_box_receives_no_edit_whatever_its_topic_order(tmp_path):
    repository = Repository(TEXT, SITE, reversed(TOPICS))
    lines = []

    assert about.synchronize(
        _project(tmp_path), write=True, run=repository, report=lines.append
    )
    assert repository.edits == [] and lines == []


def test_an_update_that_the_host_does_not_keep_is_an_error(tmp_path):
    repository = Repository("Old text.", SITE, TOPICS, keeps_edits=False)

    with pytest.raises(ValueError, match="did not keep the update: description"):
        about.synchronize(
            _project(tmp_path), write=True, run=repository, report=lambda line: None
        )
    assert len(repository.edits) == 1


@pytest.mark.parametrize(
    "options, expected",
    (
        ({"description": 'A \\"quoted\\" text.'}, "declare description once"),
        ({"description": " Padded text. "}, "trimmed line"),
        ({"description": "x" * 351}, "at most 350"),
        ({"extra": 'description = "A second description."\n'}, "description once"),
        ({"keywords": ("TNFR", "TNFR")}, "repeat an entry"),
        ({"keywords": ()}, "double-quoted strings"),
        ({"keywords": ("Topic A", "topic-a")}, "distinct repository topics"),
        ({"keywords": tuple(f"keyword {n}" for n in range(21))}, "at most 20"),
        ({"keywords": ("fine", "###")}, "repository topic"),
        ({"extra": 'keywords = ["again"]\n'}, "keywords once"),
        ({"site": "http://example.org/docs/"}, "https address"),
    ),
)
def test_texts_that_cannot_be_published_stop_before_any_request(
    tmp_path, options, expected
):
    repository = Repository()

    with pytest.raises(ValueError, match=expected):
        about.synchronize(_project(tmp_path, **options), write=True, run=repository)
    assert repository.views == 0 and repository.edits == []


def test_a_checkout_without_the_project_table_is_rejected(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[tool.other]\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"lacks the \[project\] table"):
        about.declared(tmp_path)


def test_the_command_compares_by_default_and_applies_on_request(
    tmp_path, monkeypatch, capsys
):
    repository = Repository("Old text.", SITE, TOPICS)
    monkeypatch.setattr(about, "REPO_ROOT", _project(tmp_path))
    monkeypatch.setattr(about, "_gh", repository)

    assert about.main([]) == 0
    output = capsys.readouterr().out
    assert "description: 'Old text.' becomes" in output
    assert "Nothing was changed" in output
    assert repository.edits == []

    assert about.main(["--apply"]) == 0
    assert "The About box matches" in capsys.readouterr().out
    assert repository.description == TEXT

    assert about.main([]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "The About box matches the declared description, website and topics."
    ]


def test_a_failing_client_is_reported_without_a_traceback(
    tmp_path, monkeypatch, capsys
):
    def signed_out(arguments):
        raise subprocess.CalledProcessError(4, ["gh", *arguments], stderr="no login")

    monkeypatch.setattr(about, "REPO_ROOT", _project(tmp_path))
    monkeypatch.setattr(about, "_gh", signed_out)

    assert about.main(["--apply"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("About box not synchronized:")
