"""Offline tests for the hybrid eval builder's text and span logic."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import polars as pl
from huggingface_hub.errors import GatedRepoError

if TYPE_CHECKING:
    import pytest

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


def row(dataset: str, ident: str, text: str, kind: str = "human") -> Any:
    """Build a minimal row for the dedupe tests."""
    return hybrid.Row(f"{dataset}:{ident}", ident, dataset, "d", kind, kind, text)


def loaded(*rows: Any) -> Any:
    """Wrap rows as one source's loader result."""
    source = hybrid.Loaded()
    source.rows.extend(rows)
    return source


def test_dedupe_keeps_a_text_in_the_higher_priority_dataset_only() -> None:
    sources = {
        "apt_eval": loaded(row("apt_eval", "1", "Same  text\nhere"), row("apt_eval", "2", "other")),
        "mixset": loaded(row("mixset", "1", "same text here")),
    }
    hybrid.dedupe(sources)
    assert [r.text for r in sources["mixset"].rows] == ["same text here"]
    assert [r.text for r in sources["apt_eval"].rows] == ["other"]
    assert sources["apt_eval"].dropped == {"duplicate_of:mixset": 1}


def test_dedupe_drops_label_conflicts_and_hybrids_that_equal_pure_text() -> None:
    sources = {
        "seqxgpt": loaded(row("seqxgpt", "1", "both ways", "human"), row("seqxgpt", "2", "both ways", "machine")),
        "apt_eval": loaded(row("apt_eval", "3", "unchanged", "human"), row("apt_eval", "4", "unchanged", "hybrid")),
    }
    hybrid.dedupe(sources)
    assert sources["seqxgpt"].rows == []
    assert sources["seqxgpt"].dropped == {"label_conflict": 2}
    assert [r.kind for r in sources["apt_eval"].rows] == ["human"]
    assert sources["apt_eval"].dropped == {"hybrid_identical_to_pure": 1}


def test_dedupe_keeps_variants_in_one_dataset_and_graded_hybrids_across_datasets() -> None:
    stem = "A shared opening sentence that runs well past the prefix limit. " * 5
    sources = {
        "mixset": loaded(row("mixset", "1", stem + "ending one", "hybrid")),
        "apt_eval": loaded(row("apt_eval", "2", stem + "ending two", "hybrid")),
        "beemo": loaded(
            row("beemo", "3", stem + "variant a", "machine"), row("beemo", "3b", stem + "variant b", "machine")
        ),
    }
    hybrid.dedupe(sources)
    assert [len(s.rows) for s in sources.values()] == [1, 1, 2]


def test_dedupe_drops_a_pure_text_that_starts_like_one_in_a_higher_priority_dataset() -> None:
    stem = "The same human document, re-wrapped and lightly changed at the end. " * 5
    sources = {
        "roft": loaded(row("roft", "1", stem + "tail a")),
        "seqxgpt": loaded(row("seqxgpt", "2", stem + "tail b")),
    }
    hybrid.dedupe(sources)
    assert sources["seqxgpt"].rows == []
    assert sources["seqxgpt"].dropped == {"shared_prefix_with:roft": 1}


def test_tweets_flip_the_label_and_hide_the_handles(tmp_path: Path) -> None:
    path = tmp_path / "tweets.jsonl"
    pl.DataFrame([
        {
            "id": "x_alice_1_hum",
            "group_id": "x_alice_1",
            "author": "@alice",
            "source": "human",
            "label": 1,
            "text": "hi",
        },
        {
            "id": "x_alice_1_w4",
            "group_id": "x_alice_1",
            "author": "@alice",
            "source": "ai_writer_v4",
            "label": 0,
            "text": "hey",
        },
    ]).write_ndjson(path)
    out = hybrid.load_tweets(path)
    human, machine = out.rows
    assert (human.kind, human.label, machine.kind, machine.label) == ("human", 0, "machine", 1)
    assert machine.flags == ["humanizer_tuned", "adversarial"]
    assert all("alice" not in field for r in out.rows for field in (r.id, r.group))


def test_detectrl_x_keeps_english_test_rows_and_strips_the_leaked_instruction(tmp_path: Path) -> None:
    item = {
        "human_written_text": "Given a document to generate the summary of the document. Article: Real news text.",
        "llm_generated_text": "Machine text.",
        "llm_refined_text": "Refined text.",
        "lang": "english",
        "split": "test",
        "model": "gpt-4o",
        "domain": "News",
    }
    path = tmp_path / "trinary_general_open.json"
    path.write_text(json.dumps([item, {**item, "lang": "german"}, {**item, "split": "train"}]), encoding="utf-8")
    out = hybrid.load_detectrl_x([("general", path)])
    assert [(r.kind, r.text) for r in out.rows] == [
        ("human", "Real news text."),
        ("machine", "Machine text."),
        ("hybrid", "Refined text."),
    ]
    assert out.rows[0].flags == ["instruction_stripped"]


def test_an_unavailable_source_is_skipped_with_a_reason_and_strict_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def gated() -> Any:
        raise GatedRepoError("401 gated", response=MagicMock(headers={}))

    available = {"editlens": gated, "tweets": lambda: loaded(row("tweets", "1", "ok"))}
    monkeypatch.setattr(hybrid, "sources", lambda *_args, **_kwargs: available)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(sys, "argv", ["build", "--out-dir", str(tmp_path), "--env-file", str(tmp_path / "none.env")])
    assert hybrid.main() == 0
    err = capsys.readouterr().err
    assert "skipped editlens" in err
    assert "gated dataset" in err
    assert "HF_TOKEN is not set" in err
    assert (tmp_path / "tweets.parquet").exists()

    monkeypatch.setattr(
        sys, "argv", ["build", "--out-dir", str(tmp_path), "--strict", "--env-file", str(tmp_path / "none.env")]
    )
    assert hybrid.main() == 1


def test_the_real_training_config_names_the_wildai_months_and_formats_to_avoid() -> None:
    months, formats = hybrid.wildai_training_use()
    assert {"2021-01", "2022-10"} <= months
    assert "2022-12" not in months
    assert "Product Page" in formats


def wildai_page(ident: str, month: str, fmt: str = "Personal Blog", text: str = "x" * 400) -> dict[str, object]:
    """Build a WildAI-monthly row with the columns the loader reads."""
    return {
        "id": ident,
        "month": month,
        "format": fmt,
        "pangram_label": "Human",
        "pangram_fraction_ai": 0.0,
        "text": text,
    }


def test_wildai_comparison_set_skips_training_months_and_formats_and_caps_each_month(tmp_path: Path) -> None:
    pages = [wildai_page(f"new{i}", "2024-05") for i in range(10)]
    pages += [
        wildai_page("old", "2021-03"),
        wildai_page("shop", "2024-05", "Product Page"),
        wildai_page("short", "2024-05", text="tiny"),
    ]
    pages += [wildai_page(f"other{i}", "2025-01") for i in range(3)]
    path = tmp_path / "part.parquet"
    pl.DataFrame(pages).write_parquet(path)
    kwargs = {
        "per_month": 4,
        "seed": 7,
        "training_months": frozenset({"2021-03"}),
        "excluded_formats": frozenset({"Product Page"}),
    }

    out = hybrid.load_wildai_monthly([path], **kwargs)
    months = [flag for r in out.rows for flag in r.flags]
    assert months.count("month:2024-05") == 4
    assert months.count("month:2025-01") == 3
    assert not any(r.id.endswith(("old", "shop", "short")) for r in out.rows)
    assert all((r.kind, r.label, r.reference_label) == ("unlabelled", None, "Human") for r in out.rows)
    assert [r.id for r in hybrid.load_wildai_monthly([path], **kwargs).rows] == [r.id for r in out.rows]
