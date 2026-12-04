import json
from teacher.paper import from_mineru

G = "evals/gold/bs-roformer/"
_, top = from_mineru(json.load(open("out/final/2309.02612.source.json"))["structure"])
text = {b.anchor: b.text for t in top for s in t.walk() for b in s.blocks}
walk, look, wr = (
    json.load(open(G + f)) for f in ("walk.json", "lookup.json", "writer.json")
)
steps = walk["inference"] + walk["training"]
bad = [(s["id"], a) for s in steps for a in s["anchors"] if a not in text]
bad += [(k, a) for k, v in look.items() for a in v["must"] + v["ok"] if a not in text]
print("missing anchors:", bad or "none")
wb = [
    (c["step"]["id"], b["anchor"])
    for c in wr
    for b in c["blocks"]
    if text.get(b["anchor"]) != b["text"]
]
print(
    "writer blocks not exact:",
    wb or "none",
    f"({sum(len(c['blocks']) for c in wr)} blocks checked)",
)
ids = [s["id"] for s in steps]
print(
    "steps without lookup:",
    [i for i in ids if i not in look] or "none",
    "| extra lookup keys:",
    [k for k in look if k not in ids] or "none",
)
long = [f for c in wr for f in c["note_out"]["built"] if len(f.split()) > 15]
print("built facts >15 words:", long or "none")
print(
    f"OK: {len(walk['inference'])} inference + {len(walk['training'])} training steps"
    if not (bad or wb or long) and all(i in look for i in ids)
    else "FAIL"
)
