"""A paper as a tree of sections of typed blocks, from MinerU's structured output (or a post's Markdown headings).

Every block has an anchor such as "p2.b7" (page 2, block 7), so a wiki page can cite the exact text it draws on.
Sections nest by their heading numbers ("3.2.1" is under "3.2"), since MinerU gives every heading the same level.
"""

import re
from dataclasses import dataclass, field

SKIPPED = {
    "ref_text",
    "aside_text",
    "page_header",
    "page_footer",
    "page_number",
}  # not part of the argument
NUMBER = re.compile(
    r"^\s*(\d+(?:\.\d+)*|[A-Z](?:\.\d+)+)\.?\s+"
)  # "3.2.1. Title" or "A.1 Title", not the "A" of "A Title"


@dataclass
class Block:
    anchor: str  # "p2.b7"
    kind: str  # text, equation, code, image, table, page_footnote, ...
    text: str


@dataclass
class Section:
    number: str  # "3.2.1", or "" for an unnumbered heading such as the abstract
    title: str
    blocks: list[Block] = field(default_factory=list)
    children: list["Section"] = field(default_factory=list)

    @property
    def id(self) -> str:
        return self.number or re.sub(r"\W+", "-", self.title.lower()).strip("-")

    def text(self, anchors: bool = False) -> str:
        """The section's own blocks, one per paragraph, each led by its anchor if asked."""
        return "\n\n".join(
            f"[{b.anchor}] {b.text}" if anchors else b.text for b in self.blocks
        )

    def walk(self):
        yield self
        for c in self.children:
            yield from c.walk()


def from_mineru(result: dict) -> tuple[str, list[Section]]:
    """(the title and front matter, the top-level sections), from ParseResult.to_dict(). Everything from a
    references heading on is dropped."""
    front, flat = [], []
    for page in result["pages"]:
        for b in page["blocks"]:
            text, kind = _text(b.get("content")), b["type"]
            if kind == "paragraph_title":
                if re.match(r"\W*\d*\.?\s*references\b", text, re.I):
                    return "\n".join(front), _nest(flat)
                match = NUMBER.match(text)
                flat.append(
                    Section(
                        match.group(1) if match else "", NUMBER.sub("", text).strip()
                    )
                )
            elif kind not in SKIPPED and text.strip():
                block = Block(f"p{page['page_idx']}.b{b['index']}", kind, text.strip())
                flat[-1].blocks.append(block) if flat else front.append(block.text)
    return "\n".join(front), _nest(flat)


def from_markdown(markdown: str) -> list[Section]:
    """Sections at `#` headings, for a blog post; anchors count paragraphs ("p0.b12")."""
    flat, k = [Section("", "Opening")], 0
    for para in re.split(r"\n\s*\n", markdown):
        if heading := re.match(r"#+\s+(.*)", para.strip()):
            match = NUMBER.match(heading.group(1))
            flat.append(
                Section(
                    match.group(1) if match else "",
                    NUMBER.sub("", heading.group(1)).strip(),
                )
            )
        elif para.strip():
            flat[-1].blocks.append(Block(f"p0.b{k}", "text", para.strip()))
            k += 1
    return _nest([s for s in flat if s.blocks or s.title != "Opening"])


def _nest(flat: list[Section]) -> list[Section]:
    """Numbered sections under the nearest earlier section whose number is a prefix of theirs."""
    top: list[Section] = []
    for s in flat:
        parent = next((p for p in reversed(flat[: flat.index(s)]) if p.number and s.number.startswith(p.number + ".")), None)  # fmt: skip
        (parent.children if parent else top).append(s)
    return top


def _text(content) -> str:
    """Plain text of a block's content, inline maths as $...$, a figure or table by its caption."""
    if isinstance(content, str):
        return content
    parts = []
    for c in content or []:
        kind, inner = c.get("type", ""), c.get("content")
        if kind.endswith("_body") and kind not in ("algorithm_body", "table_body"):
            continue  # an image's pixels
        text = _text(inner)
        parts.append(f"${text}$" if kind == "equation_inline" else text)
    return "".join(parts)
