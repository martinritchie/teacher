"""Fixtures shared by every test: airplane mode, the PDF's saved Markdown, a stub script model, and stub speech.

Unit tests (everything not marked `functional`) touch no network, GPU or model: the PDF reads as MinerU's saved
Markdown of it, the script model is a pydantic-ai FunctionModel whose replies follow each agent's phase, and speech
returns silence. Helpers the tests call directly are in teacher.testing.
"""

import json
import os
import socket
import re
import tempfile
from pathlib import Path
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile

import teacher.commands.evaluate as eval_mod
import semchunk

import teacher.commands.run as run_mod
import teacher.episode as episode
import teacher.llm as llm_mod
import teacher.part as part
import teacher.results as results
import teacher.servers as servers
import teacher.source as source
import teacher.tts as tts_mod
from teacher.settings import (
    SAMPLE_RATE,
)
from teacher.testing import (
    BIG_PICTURE,
    CONTRIBUTIONS,
    CREDITS,
    INTRODUCTION,
    SHORT_MARKDOWN,
    PDF,
    PHASES,
    Calls,
    block,
    component,
    method,
    run,
    spelled,
)

os.environ |= {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
}  # tokenizers from the local cache only
LOOPBACK = {"127.0.0.1", "::1", "localhost"}
CHUNKERIFY = semchunk.chunkerify


@pytest.fixture(autouse=True)
def unit(request, monkeypatch):
    """Airplane mode for unit tests: sockets reach loopback only. The PDF reads as a short version of its saved
    Markdown (MinerU on the GPU is in a functional test), and tokens are counted as words (loading a real
    tokenizer takes seconds). Eval results go to a temporary log. `tokenizers` records whose tokenizer chunking asked for."""
    if not request.node.get_closest_marker("functional"):
        return _unit(monkeypatch)


@pytest.fixture
def llm(monkeypatch):
    """No server process; the script model is a FunctionModel. Each agent's instructions identify its phase."""
    return _llm(monkeypatch)


@pytest.fixture
def checked(monkeypatch):
    """A listener and a checker review each part (part.CHECK_PARTS), for the tests of that loop."""
    monkeypatch.setattr(part, "CHECK_PARTS", True)


@pytest.fixture
def tts(monkeypatch):
    """Stub speech: record the paragraphs and the voice, and return a short silence."""
    return _tts(monkeypatch)


@pytest.fixture(scope="session")
def episode_run(tmp_path_factory):
    """One `teacher run` of the paper with the stubs' default replies, shared by the tests that only read what it
    did (each run costs a dozen stub calls). Its `llm` and `tts` are the calls made, `out` the output folder."""
    with pytest.MonkeyPatch.context() as mp:
        _unit(mp)
        llm, tts, out = _llm(mp), _tts(mp), tmp_path_factory.mktemp("episode")
        run(PDF, "--out", out)
    return SimpleNamespace(llm=llm, tts=tts, out=out)


def _unit(monkeypatch):
    connect = socket.socket.connect

    def offline(sock, address):
        if sock.family != socket.AF_UNIX and address[0] not in LOOPBACK:
            raise OSError(
                f"Unit tests are offline: {address}. Mark the test functional, or stub the call."
            )
        return connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", offline)
    monkeypatch.setattr(
        results, "LOG", Path(tempfile.mkdtemp()) / "log.jsonl"
    )  # never the repo's eval log
    monkeypatch.setattr(
        source, "_read_pdf", lambda data: (SHORT_MARKDOWN.read_text(), None)
    )
    tokenizers = []

    def chunkerify(tokenizer, max_tokens):
        tokenizers.append(tokenizer)
        return CHUNKERIFY(lambda text: len(text.split()), max_tokens)

    monkeypatch.setattr(episode.semchunk, "chunkerify", chunkerify)
    return tokenizers


def _llm(monkeypatch):
    calls = Calls()
    calls.verdicts, calls.introductions, calls.parts, calls.contributions = (
        [],
        [],
        [],
        [],
    )
    calls.credits = []
    calls.details, calls.splits, calls.verdict, calls.started = [], {}, "stated", 0
    calls.gaps, calls.quote, calls.unsupported = [], None, []
    calls.settings, calls.components, calls.inside = {}, None, {}

    def reply(messages, info: AgentInfo, model: str):
        if calls.error:
            raise calls.error
        phase = PHASES[(info.instructions or "").splitlines()[0]]
        prompt = str(messages[-1].parts[-1].content)  # a retry's content is a list
        calls.settings[phase] = info.model_settings
        calls.append(SimpleNamespace(phase=phase, prompt=prompt, model=model))
        k = len(calls.of(phase))
        problems = calls.verdicts.pop(0) if phase == "check" and calls.verdicts else []
        n = len(re.findall(r'<chunk number="', prompt))
        components = calls.components or [
            component(1, list(range(1, n + 1)))
        ]  # one, to keep the calls few
        text = {
            "introduction": lambda: json.dumps({"text": calls.introductions.pop(0) if calls.introductions else INTRODUCTION}),
            "credits": lambda: json.dumps(calls.credits.pop(0) if calls.credits else CREDITS),
            "contributions": lambda: json.dumps(calls.contributions.pop(0) if calls.contributions else CONTRIBUTIONS),
            "notes": lambda: f"Notes {k}.",
            "outline": lambda: json.dumps(method(components)),
            "parse": lambda: json.dumps({"why": "Stub.", "changed": "$" in block(prompt, "paper") + block(prompt, "parse")}),
            "judge": lambda: json.dumps({"verdict": calls.verdict, "quote": calls.quote if calls.quote is not None else block(prompt, "narration").split("\n")[0]}),
            "leaf notes": lambda: json.dumps({"notes": [f"Note {spelled(k)} a.", f"Note {spelled(k)} b."]}),
            "notes check": lambda: json.dumps({"problems": calls.gaps.pop(0) if calls.gaps else []}),
            "grounding": lambda: json.dumps({"problems": calls.unsupported.pop(0) if calls.unsupported else []}),
            "split": lambda: json.dumps({"subsections": [{"title": t, "starts_with": w} for t, w in calls.splits.get(block(prompt, "path").split(" > ")[-1], calls.splits.get("*", []))]}),
            "detail": lambda: (lambda d: d if isinstance(d, str) else json.dumps(d))(calls.details.pop(0) if calls.details else {"purpose": f"Purpose {k}.", "intuition": f"Example {k}.", "inputs": "x", "steps": [f"Detailed step {k}.", "Then hand it on."], "outputs": "y"}),
            "big picture": lambda: BIG_PICTURE,
            "tag": lambda: json.dumps({"kind": "method", "about": "About."}),
            "topics": lambda: json.dumps({"topics": [{"name": f"name {k}", "summary": "Does."}]}),
            "collate": lambda: json.dumps({"parts": [{"name": f"part {s}", "summary": "Does.", "sections": [s], "pieces": [c for c, p in calls.inside.items() if p == f"part {s}"]} for s in re.findall(r"(?m)^## (\S+)", prompt)]}),
            "file": lambda: json.dumps({"part": re.findall(r"(?m)^- (.+?)(?: \(a piece of .+?\))?: ", prompt)[0]}),
            "job": lambda: json.dumps({"job": False}),
            "walk": lambda: json.dumps({"steps": [{"name": "the transform in", "does": "Turns the input into features.", "anchor": "p0.b0"}]}),
            "page": lambda: json.dumps({"what": f"What {k}.", "why": "", "why_quote": "", "intuition": "Picture.", "inputs": "x", "outputs": "y", "hands_to": [], "steps": [f"Page step {k}.", "Then hand it on."], "terms": [{"name": "the code", "meaning": "A vector."}], "numbers": [], "sources": []}),
            "pipeline": lambda: json.dumps({"order": list(reversed(re.findall(r'<part name="([^"]+)">', prompt))), "links": [], "result": ""}),
            "intuition": lambda: f"Intuition {spelled(k)}.",
            "implementation": lambda: f"Implementation {spelled(k)}.",
            "method": lambda: calls.parts.pop(0) if calls.parts else f"Part {spelled(k)}.",
            "reconstruct": lambda: json.dumps({"pseudocode": f"Code {k}."}),
            "check": lambda: problems if isinstance(problems, str) else json.dumps({"problems": problems}),
        }[phase]()  # fmt: skip
        return ModelResponse(parts=[TextPart(text)])

    @contextmanager
    def no_server(cmd, log, port=None):
        calls.started += 1
        calls.server = (
            cmd if cmd[0] == "vllm" else calls.server
        )  # the script model's, not the voice's
        yield "http://server"

    def stub(
        name,
    ):  # named like the real model, since its settings are looked up by name
        return FunctionModel(lambda m, i: reply(m, i, name), model_name=name, profile=ModelProfile(supports_json_schema_output=True))  # fmt: skip

    def served(name, url):
        calls.served = name
        return stub(name)

    monkeypatch.setattr(servers, "vllm_server", no_server)
    monkeypatch.setattr(servers, "served", served)
    monkeypatch.setattr(servers, "claude", stub)  # no Anthropic API calls in tests
    monkeypatch.setattr(eval_mod, "claude", stub)
    monkeypatch.setattr(
        llm_mod, "PARALLEL", 1
    )  # stub replies are numbered in call order
    return calls


def _tts(monkeypatch):
    calls = []

    def synthesize(paragraphs, voice):
        calls.append(SimpleNamespace(script="\n\n".join(paragraphs), voice=voice.name))
        return [
            np.zeros(SAMPLE_RATE // 100) for _ in paragraphs
        ]  # a short MP3 encodes quickly

    monkeypatch.setattr(run_mod, "synthesize", synthesize)
    monkeypatch.setattr(tts_mod, "PAUSE_SECONDS", 0.01)
    return calls
