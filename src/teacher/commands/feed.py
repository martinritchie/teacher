"""`teacher feed`: the show as a podcast feed. Every entry of the BibTeX file with an MP3 becomes an item, so a
podcast app subscribed to the feed's URL downloads each new episode; the MP3s' ID3 chapters show in the app."""

import subprocess
from email.utils import format_datetime
from datetime import datetime, timezone
from html import escape
from pathlib import Path

import typer

from teacher.commands.batch import entries, source_of

REPO = "https://github.com/martinritchie/teacher"
MEDIA = "https://media.githubusercontent.com/media/martinritchie/teacher/main/episodes"  # Git LFS files, served


def feed(
    bib: Path = typer.Option(
        Path("episodes/episodes.bib"), help="BibTeX file of the show's papers"
    ),
    episodes: Path = typer.Option(
        Path("episodes"), help="Where <key>.md and <key>.mp3 are"
    ),
    media: str = typer.Option(MEDIA, help="URL the MP3s are served from"),
    out: Path = typer.Option(Path("episodes/feed.xml"), help="The feed"),
):
    """Write an RSS feed of every episode in <bib> with an MP3, newest first. Subscribe to its raw URL on GitHub."""
    items = [_item(key, fields, episodes / f"{key}.mp3", media) for key, fields in entries(bib.read_text())
             if (episodes / f"{key}.mp3").exists()]  # fmt: skip
    items.sort(key=lambda i: i[0], reverse=True)
    out.write_text(f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
<channel>
<title>Teacher</title>
<link>{REPO}</link>
<description>ML papers read as podcast episodes, made on one local GPU.</description>
<language>en</language>
<itunes:explicit>false</itunes:explicit>
{"".join(xml for _, xml in items)}</channel>
</rss>
""")
    typer.echo(f"Wrote {out}: {len(items)} episode(s)")


def _item(
    key: str, fields: dict[str, str], mp3: Path, media: str
) -> tuple[datetime, str]:
    """(publication date, <item>). The date is when the MP3 was first committed, else its file time."""
    added = subprocess.run(["git", "log", "--diff-filter=A", "--format=%aI", "--", mp3.name], cwd=mp3.parent, capture_output=True, text=True).stdout.split()  # fmt: skip
    date = (
        datetime.fromisoformat(added[-1])
        if added
        else datetime.fromtimestamp(mp3.stat().st_mtime, timezone.utc)
    )
    clean = lambda s: escape(s.replace("\\&", "&").replace("{", "").replace("}", ""))  # noqa: E731
    notes = f"{fields.get('author', '').replace(' and ', ', ')} ({fields.get('year', '')}). {source_of(fields)}"
    return (
        date,
        f"""<item>
<title>{clean(fields.get("title", key))}</title>
<description>{clean(notes)}</description>
<link>{escape(source_of(fields))}</link>
<guid isPermaLink="false">{escape(key)}</guid>
<pubDate>{format_datetime(date)}</pubDate>
<enclosure url="{escape(f"{media}/{key}.mp3")}" length="{mp3.stat().st_size}" type="audio/mpeg"/>
</item>
""",
    )
