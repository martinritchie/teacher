"""`teacher feed` (commands/feed.py): the show's BibTeX file in, an RSS feed of the episodes that have an MP3 out."""

import xml.dom.minidom

from typer.testing import CliRunner

from teacher.cli import app

BIB = r"""@misc{made,
      title={Reading \& Writing {Weights}},
      author={Ada Lovelace and Alan Turing},
      year={2026},
      eprint={2601.00001},
}

@misc{requested,
      title={Not Made Yet},
      url={https://example.com/post/},
}
"""


def test_each_episode_with_an_mp3_is_an_item_served_from_media(tmp_path):
    """Only entries with an MP3 are items; each links its MP3 under --media with its size, and its source."""
    (tmp_path / "show.bib").write_text(BIB)
    (tmp_path / "made.mp3").write_bytes(b"ID3" + b"\0" * 97)
    args = ["feed", "--bib", tmp_path / "show.bib", "--episodes", tmp_path, "--media", "https://host/ep", "--out", tmp_path / "feed.xml"]  # fmt: skip
    assert CliRunner().invoke(app, list(map(str, args))).exit_code == 0
    items = xml.dom.minidom.parse(str(tmp_path / "feed.xml")).getElementsByTagName(
        "item"
    )
    assert len(items) == 1
    text = lambda tag: items[0].getElementsByTagName(tag)[0].firstChild.data  # noqa: E731
    assert text("title") == "Reading & Writing Weights"
    assert text("guid") == "made" and text("link") == "https://arxiv.org/abs/2601.00001"
    assert "Ada Lovelace, Alan Turing (2026)" in text("description")
    enclosure = items[0].getElementsByTagName("enclosure")[0]
    assert enclosure.getAttribute("url") == "https://host/ep/made.mp3"
    assert enclosure.getAttribute("length") == "100"
