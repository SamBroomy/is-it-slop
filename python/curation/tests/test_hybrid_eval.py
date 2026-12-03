"""Offline tests for the hybrid eval builder's text and span logic."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

SCRIPT = Path(__file__).resolve().parents[1] / "hybrid_eval" / "build_hybrid_eval.py"
spec = importlib.util.spec_from_file_location("build_hybrid_eval", SCRIPT)
assert spec is not None
assert spec.loader is not None
hybrid = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = hybrid
spec.loader.exec_module(hybrid)


def edit(name: str, source: str, *ops: dict[str, Any]) -> dict[str, Any]:
    """One CoAuthor text event carrying a Quill delta."""
    return {"eventName": name, "eventSource": source, "textDelta": {"ops": list(ops)}}


def session(prompt: str, *events: dict[str, Any]) -> list[dict[str, Any]]:
    """Build a CoAuthor log whose initial event holds the prompt."""
    return [{"eventName": "system-initialize", "eventSource": "api", "textDelta": "", "currentDoc": prompt}, *events]


def test_replay_attributes_each_character_and_drops_the_prompt() -> None:
    events = session(
        "Prompt\n",
        edit("text-insert", "user", {"retain": 7}, {"insert": "Hello world"}),
        edit("text-insert", "api", {"retain": 13}, {"insert": "big "}),  # 7 prompt chars + "Hello ": before "world"
    )
    text, spans = hybrid.replay_session(events)
    assert text == "Hello big world"
    assert spans == [
        {"start": 0, "end": 6, "source": "human"},
        {"start": 6, "end": 10, "source": "ai"},
        {"start": 10, "end": 15, "source": "human"},
    ]


def test_deleting_and_typing_over_ai_text_leaves_the_writers_characters_human() -> None:
    events = session(
        "P\n",
        edit("text-insert", "api", {"retain": 2}, {"insert": "robot"}),
        edit("text-delete", "user", {"retain": 2}, {"delete": 2}),  # removes "ro"
        edit("text-insert", "user", {"retain": 2}, {"insert": "h"}),
    )
    text, spans = hybrid.replay_session(events)
    assert text == "hbot"
    assert [(s["source"], text[s["start"] : s["end"]]) for s in spans] == [("human", "h"), ("ai", "bot")]


def test_a_session_without_accepted_suggestions_is_human() -> None:
    row = hybrid.coauthor_row(
        "a/b.jsonl", session("P\n", edit("text-insert", "user", {"retain": 2}, {"insert": "mine"}))
    )
    assert (row.kind, row.label, row.ai_fraction) == ("human", 0, 0.0)
    assert row.flags == ["no_accepted_suggestions"]


def test_coauthor_domain_follows_the_opinion_prompt_stem() -> None:
    opinion = "Should X?\n\nWhy?\n\n---\n\nIn my opinion,\n"
    story = "A premise.\n\nWith a blank line inside.\n"
    assert hybrid.coauthor_row("o.jsonl", session(opinion)).domain == "argumentative"
    assert hybrid.coauthor_row("s.jsonl", session(story)).domain == "creative"


def roft_record(model: str, prompt: str, generation: str) -> dict[str, object]:
    """Build a RoFT row with the columns the builder reads."""
    return {
        "model": model,
        "prompt": "7",
        "generation": "9",
        "dataset": "Short Stories",
        "prompt_body": prompt,
        "gen_body": generation,
    }


def test_roft_spans_cut_the_text_at_the_boundary() -> None:
    row = hybrid.roft_row(roft_record("gpt2", "One._SEP_Two.", "Three._SEP_Four."))
    assert row.text == "One. Two. Three. Four."
    assert row.spans is not None
    assert [(s["source"], row.text[s["start"] : s["end"]]) for s in row.spans] == [
        ("human", "One. Two."),
        ("ai", "Three. Four."),
    ]
    assert row.ai_fraction == len("Three. Four.") / len(row.text)


def test_roft_cuts_long_generations_and_keeps_human_documents_whole() -> None:
    long = "_SEP_".join(f"G{i}." for i in range(30))
    row = hybrid.roft_row(roft_record("gpt2", "A._SEP_B.", long))
    assert row.text.count(".") == hybrid.ROFT_SENTENCES
    assert "cut_to_10_sentences" in row.flags
    human = hybrid.roft_row(roft_record("human", "A._SEP_B._SEP_C.", ""))
    assert (human.kind, human.label, human.spans) == ("human", 0, None)


def test_preambles_are_stripped_and_reported() -> None:
    assert hybrid.strip_preamble("Refined response: Hello there.") == ("Hello there.", ["preamble_stripped"])
    assert hybrid.strip_preamble("Here is the revised text:\nHello there.") == ("Hello there.", ["preamble_stripped"])
    assert hybrid.strip_preamble("Certainly, the answer is no.") == ("Certainly, the answer is no.", [])
