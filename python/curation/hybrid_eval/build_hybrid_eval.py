# /// script
# requires-python = ">=3.12"
# dependencies = ["polars==2.2.0", "huggingface-hub>=2.4.0", "ijson>=3.3", "python-dotenv>=1.2.4"]
# ///
"""Build eval-only parquets of human/AI hybrid text from public sources.

Nothing here feeds training: the output is a local offline check of how a detector treats text that
is partly human and partly machine. See `README.md` in this folder for the audit of each source.

    uv run --script build_hybrid_eval.py --out-dir /path/to/hybrid_eval

Every row of every output file has the same columns:

    id, group    stable row id, and an id shared by all variants of one source document
    dataset      beemo | mixset | roft | seqxgpt | coauthor | apt_eval | editlens | editlens_grammarly
                 | detectrl_x | tweets | wildai_monthly
    domain       the source's own genre or task label
    kind         human | machine | hybrid | unlabelled (no ground truth, see `reference_label`)
    provenance   how the text came about (human, machine, human_edited_machine, llm_edited_machine,
                 llm_revised_human, human_prefix_machine_suffix, human_with_ai_suggestions)
    label        0 human, 1 machine, null for hybrid (a hybrid has no single binary label)
    ai_fraction  share of characters written by a model, where the source says (null if unknown)
    edit_score   the source's own graded measure of how much AI changed a text (EditLens only)
    reference_label, reference_ai_fraction
                 another detector's verdict and AI share for the text (WildAI only): an opinion
                 to compare tools against, never ground truth
    spans        [{start, end, source: human|ai}] in Unicode code points of `text`, where known
    generator    the model behind the machine text, where known
    flags        repairs and caveats applied to this row
    text         the text, as the source gives it except for the repairs listed in `flags`
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import sys
import tomllib
import urllib.request
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, TypedDict
from urllib.error import URLError

import ijson
import polars as pl
from dotenv import find_dotenv, load_dotenv
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable


class Span(TypedDict):
    """A stretch of `text` written by one source, in code points."""

    start: int
    end: int
    source: str


SPAN = pl.Struct({"start": pl.Int64, "end": pl.Int64, "source": pl.Utf8})
SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "id": pl.Utf8,
    "group": pl.Utf8,
    "dataset": pl.Utf8,
    "domain": pl.Utf8,
    "kind": pl.Utf8,
    "provenance": pl.Utf8,
    "label": pl.Int8,
    "ai_fraction": pl.Float64,
    "edit_score": pl.Float64,
    "reference_label": pl.Utf8,
    "reference_ai_fraction": pl.Float64,
    "spans": pl.List(SPAN),
    "generator": pl.Utf8,
    "flags": pl.List(pl.Utf8),
    "text": pl.Utf8,
}

COAUTHOR_URL = (
    "https://drive.usercontent.google.com/download?id=1C9FCCsyY-5I7mcBHi-__R7lxHkGX_-9Q&export=download&confirm=t"
)
ROFT_SENTENCES = 10
"""RoFT shows ten sentences; longer generations are cut to that (an assumption, see the README)."""

# An LLM's lead-in to an edited text ("Refined response: ...", "Here is the revised text: ...").
PREAMBLE = re.compile(
    r"^\s*(?:(?:refined|revised|edited|improved|rewritten)(?: ai-generated)? (?:response|text|version)"
    r"|here(?: is|'s) [^\n:]{0,80}|(?:sure|certainly|of course)[^\n:]{0,80}):[ \t]*\n?\s*",
    re.IGNORECASE,
)


@dataclass(slots=True)
class Row:
    """One eval text and what is known about who wrote it."""

    id: str
    group: str
    dataset: str
    domain: str
    kind: str
    provenance: str
    text: str
    label: int | None = None
    ai_fraction: float | None = None
    edit_score: float | None = None
    reference_label: str | None = None
    reference_ai_fraction: float | None = None
    spans: list[Span] | None = None
    generator: str | None = None
    flags: list[str] = field(default_factory=list)


@dataclass(slots=True)
class Loaded:
    """A source's rows plus a count of what was left out and why."""

    rows: list[Row] = field(default_factory=list)
    dropped: Counter[str] = field(default_factory=Counter)

    def add(self, row: Row) -> None:
        """Keep `row` unless its text is blank."""
        if row.text.strip():
            self.rows.append(row)
        else:
            self.dropped["blank_text"] += 1


def digest(text: str) -> str:
    """Short stable id for a piece of text."""
    return hashlib.sha1(text.encode(), usedforsecurity=False).hexdigest()[:12]


def snake(name: str) -> str:
    """`Open QA` -> `open_qa`."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def strip_preamble(text: str) -> tuple[str, list[str]]:
    """Remove an LLM's lead-in line, reporting it as a flag."""
    stripped = PREAMBLE.sub("", text, count=1)
    return (stripped, ["preamble_stripped"]) if stripped != text else (text, [])


def runs(chars: list[tuple[str, str]]) -> tuple[str, list[Span]]:
    """Join `(char, source)` pairs into text plus the spans of consecutive characters of one source."""
    spans: list[Span] = []
    for at, (_, source) in enumerate(chars):
        if spans and spans[-1]["source"] == source and spans[-1]["end"] == at:
            spans[-1]["end"] = at + 1
        else:
            spans.append({"start": at, "end": at + 1, "source": source})
    return "".join(c for c, _ in chars), spans


# --- Beemo -------------------------------------------------------------------------------------


def load_beemo(path: Path) -> Loaded:
    """Beemo: a human answer, a machine answer, and edits of the machine answer, per prompt."""
    out = Loaded()
    for row in pl.read_parquet(path).iter_rows(named=True):
        base = f"beemo:{row['id']}"
        group, domain, generator = f"beemo:{row['prompt_id']}", snake(row["category"]), row["model"]

        def add(
            suffix: str,
            kind: str,
            provenance: str,
            text: str,
            *,
            who: str | None = None,
            flags: list[str] | None = None,
            _row: dict[str, object] = row,
            _base: str = base,
            _group: str = group,
            _domain: str = domain,
            _generator: str = generator,
        ) -> None:
            label = {"human": 0, "machine": 1}.get(kind)
            gen = _generator if kind == "machine" else (f"{_generator}+{who}" if who else _generator)
            out.add(
                Row(
                    f"{_base}:{suffix}",
                    _group,
                    "beemo",
                    _domain,
                    kind,
                    provenance,
                    text,
                    label=label,
                    generator=None if kind == "human" else gen,
                    flags=flags or [],
                )
            )

        add("human", "human", "human", row["human_output"])
        machine, flags = strip_preamble(row["model_output"])
        add("machine", "machine", "machine", machine, flags=flags)
        if (row["human_edits"] or "").strip() == machine.strip():
            out.dropped["human_edit_identical_to_machine"] += 1
        else:
            add("human_edit", "hybrid", "human_edited_machine", row["human_edits"], who="human")
        for editor in ("llama-3.1-70b", "gpt-4o"):
            # The edits are stored as the Python repr of a list of {prompt name: text} dicts.
            for item in ast.literal_eval(row[f"{editor}_edits"] or "[]"):
                for prompt_name, edited in (item or {}).items():
                    if not edited:
                        continue
                    text, flags = strip_preamble(edited)
                    if text.strip() == machine.strip():
                        out.dropped["llm_edit_identical_to_machine"] += 1
                    else:
                        add(f"{editor}:{prompt_name}", "hybrid", "llm_edited_machine", text, who=editor, flags=flags)
    return out


# --- MixSet ------------------------------------------------------------------------------------

MIXSET_HUMAN_OPERATION = "MGT_"
"""Categories starting with this are a human revising machine text; the rest are an LLM operating."""


def load_mixset(paths: Iterable[Path]) -> Loaded:
    """MixSet: pure originals plus one revision of each, labelled by who did the revising."""
    out = Loaded()
    seen: set[str] = set()
    for path in paths:
        for row in json.loads(path.read_text(encoding="utf-8")):
            category, original, revised = row["mixset_category"], row["original"], row["revised"]
            original_is_machine = row.get("model") is not None
            group, domain = f"mixset:{digest(original)}", snake(row["category"])
            if original not in seen:
                seen.add(original)
                out.add(
                    Row(
                        f"mixset:{digest(original)}:original",
                        group,
                        "mixset",
                        domain,
                        "machine" if original_is_machine else "human",
                        "machine" if original_is_machine else "human",
                        original,
                        label=int(original_is_machine),
                        generator=row.get("model"),
                    )
                )
            if revised == original:
                out.dropped["revision_identical_to_original"] += 1
                continue
            if category.startswith(MIXSET_HUMAN_OPERATION):
                provenance = "human_edited_machine"
            elif original_is_machine:
                provenance = "llm_edited_machine"  # a `*_humanize` pass over machine text
            else:
                provenance = "llm_revised_human"
            llm = None if category.startswith(MIXSET_HUMAN_OPERATION) else category.split("_", 1)[0]
            out.add(
                Row(
                    f"mixset:{row['id']}",
                    group,
                    "mixset",
                    domain,
                    "hybrid",
                    provenance,
                    revised,
                    generator=llm,
                    flags=[f"operation:{category}"],
                )
            )
    return out


# --- RoFT --------------------------------------------------------------------------------------


def roft_row(record: dict[str, object]) -> Row | None:
    """One RoFT document: the human prompt sentences, then the generated continuation."""
    human = [s.strip() for s in str(record["prompt_body"]).split("_SEP_") if s.strip()]
    machine = [s.strip() for s in str(record["gen_body"] or "").split("_SEP_") if s.strip()]
    flags: list[str] = []
    if len(human) + len(machine) > ROFT_SENTENCES:
        machine = machine[: max(ROFT_SENTENCES - len(human), 0)]
        flags.append(f"cut_to_{ROFT_SENTENCES}_sentences")
    if not human:
        return None
    ident = f"roft:{record['prompt']}:{record['generation']}:{record['model']}"
    group, domain = f"roft:{record['prompt']}", snake(str(record["dataset"]))
    if record["model"] == "human" or not machine:
        return Row(ident, group, "roft", domain, "human", "human", " ".join(human), label=0, flags=flags)
    prefix = " ".join(human)
    suffix = " ".join(machine)
    text = f"{prefix} {suffix}"
    spans: list[Span] = [
        {"start": 0, "end": len(prefix), "source": "human"},
        {"start": len(prefix) + 1, "end": len(text), "source": "ai"},
    ]
    return Row(
        ident,
        group,
        "roft",
        domain,
        "hybrid",
        "human_prefix_machine_suffix",
        text,
        ai_fraction=len(suffix) / len(text),
        spans=spans,
        generator=str(record["model"]),
        flags=flags,
    )


def load_roft(path: Path) -> Loaded:
    """RoFT: one row per distinct (prompt, generation), however many annotators saw it."""
    out = Loaded()
    frame = pl.read_csv(path, infer_schema_length=20_000, ignore_errors=True)
    unique = frame.unique(subset=["prompt", "generation", "model"], keep="first", maintain_order=True)
    out.dropped["repeat_annotations_of_one_document"] = frame.height - unique.height
    for record in unique.iter_rows(named=True):
        row = roft_row(record)
        if row is None:
            out.dropped["no_human_prompt"] += 1
        else:
            out.add(row)
    return out


# --- SeqXGPT -----------------------------------------------------------------------------------


def load_seqxgpt(path: Path) -> Loaded:
    """SeqXGPT (a mirror): whole-document human or AI text from older generators."""
    out = Loaded()
    for row in pl.read_parquet(path).iter_rows(named=True):
        is_ai = row["label"] == "ai"
        flags = ["html_entities_left_in"] if re.search(r"&(?:amp|lt|gt|quot|#\d+);", row["text"]) else []
        out.add(
            Row(
                f"seqxgpt:{row['id']}",
                f"seqxgpt:{row['id']}",
                "seqxgpt",
                snake(row["domain"]),
                "machine" if is_ai else "human",
                "machine" if is_ai else "human",
                row["text"],
                label=int(is_ai),
                generator=row["agent"] if is_ai else None,
                flags=flags,
            )
        )
    return out


# --- CoAuthor ----------------------------------------------------------------------------------


def replay_session(events: list[dict[str, Any]]) -> tuple[str, list[Span]]:
    """Replay a CoAuthor event log into the final text and who wrote each stretch of it.

    Text edits are Quill deltas. Inserts by the writer count as human and inserts made when a
    GPT-3 suggestion is accepted (`eventSource == "api"`) count as AI; the study's own prompt is
    dropped. Characters the writer types over or inside accepted text keep their own source.
    """
    chars: list[tuple[str, str]] = [(c, "prompt") for c in str(events[0]["currentDoc"])]
    for event in events[1:]:
        delta = event["textDelta"]
        if not delta or event["eventName"] not in {"text-insert", "text-delete"}:
            continue
        source = "ai" if event["eventSource"] == "api" else "human"
        at = 0
        for op in delta["ops"]:
            if "retain" in op:
                at += op["retain"]
            elif "insert" in op:
                inserted = [(c, source) for c in op["insert"]]
                chars[at:at] = inserted
                at += len(inserted)
            elif "delete" in op:
                del chars[at : at + op["delete"]]
    kept = [pair for pair in chars if pair[1] != "prompt"]
    while kept and kept[0][0].isspace():
        kept.pop(0)
    while kept and kept[-1][0].isspace():
        kept.pop()
    return runs(kept)


def coauthor_row(name: str, events: list[dict[str, Any]]) -> Row:
    """One writing session as a row."""
    prompt = str(events[0]["currentDoc"])
    text, spans = replay_session(events)
    ai_chars = sum(s["end"] - s["start"] for s in spans if s["source"] == "ai")
    # Every opinion prompt ends with the stem "In my opinion,"; story prompts are a premise.
    domain = "argumentative" if "In my opinion," in prompt else "creative"
    ident = f"coauthor:{Path(name).stem}"
    flags = [] if ai_chars else ["no_accepted_suggestions"]
    return Row(
        ident,
        f"coauthor:{digest(prompt)}",
        "coauthor",
        domain,
        "hybrid" if ai_chars else "human",
        "human_with_ai_suggestions" if ai_chars else "human",
        text,
        label=None if ai_chars else 0,
        ai_fraction=ai_chars / len(text) if text else None,
        spans=spans,
        generator="gpt3" if ai_chars else None,
        flags=flags,
    )


def load_coauthor(archive: Path) -> Loaded:
    """CoAuthor: every writing session in the released archive."""
    out = Loaded()
    with zipfile.ZipFile(archive) as zf:
        for name in sorted(n for n in zf.namelist() if n.endswith(".jsonl")):
            events = [json.loads(line) for line in zf.read(name).decode().splitlines() if line.strip()]
            if events and events[0]["eventName"] == "system-initialize":
                out.add(coauthor_row(name, events))
            else:
                out.dropped["no_initial_event"] += 1
    return out


# --- APT-Eval ----------------------------------------------------------------------------------


def load_apt_eval(polished: Path, originals: Path) -> Loaded:
    """APT-Eval: human texts and LLM-polished versions of them at graded polishing strengths.

    The release does not say which polished text came from which original, so each row is its own
    group. `polishing_percent` is the share of the original handed to the polisher, not a measured
    share of AI characters, so it is kept in `flags` rather than `ai_fraction`.
    """
    out = Loaded()
    for record in pl.read_csv(originals, infer_schema_length=0).iter_rows(named=True):
        out.add(
            Row(
                f"apt_eval:original:{record['id']}",
                f"apt_eval:original:{record['id']}",
                "apt_eval",
                record["domain"],
                "human",
                "human",
                record["generation"],
                label=0,
            )
        )
    for record in pl.read_csv(polished, infer_schema_length=0).iter_rows(named=True):
        strength = record["polishing_degree"] or f"{record['polishing_percent']}_percent"
        out.add(
            Row(
                f"apt_eval:{record['id']}",
                f"apt_eval:{record['id']}",
                "apt_eval",
                record["domain"],
                "hybrid",
                "llm_revised_human",
                record["generation"],
                generator=record["polisher"],
                flags=[f"polish:{record['polish_type']}", f"strength:{strength}"],
            )
        )
    return out


# --- Tweets (stress test) ----------------------------------------------------------------------

TWEET_WRITERS = {
    "ai_opus_std": ("claude-opus", []),
    "ai_opus_casual": ("claude-opus", ["casual_prompt"]),
    "ai_writer_v3": ("writer-v3", ["humanizer_tuned"]),
    "ai_writer_v4": ("writer-v4", ["humanizer_tuned", "adversarial"]),
}


def load_tweets(path: Path) -> Loaded:
    """Tweets (eval split): matched-topic human and AI tweets, some from writers tuned to sound human.

    The source labels human as 1; here human is 0. Author handles are left out, and the ids that
    contain them are hashed.
    """
    out = Loaded()
    for record in pl.read_ndjson(path).iter_rows(named=True):
        ident = f"tweets:{digest(record['id'])}"
        group = f"tweets:{digest(record['group_id'])}"
        if record["source"] == "human":
            out.add(Row(ident, group, "tweets", "tweet", "human", "human", record["text"], label=0))
            continue
        generator, flags = TWEET_WRITERS[record["source"]]
        out.add(
            Row(
                ident,
                group,
                "tweets",
                "tweet",
                "machine",
                "machine",
                record["text"],
                label=1,
                generator=generator,
                flags=flags,
            )
        )
    return out


# --- EditLens ----------------------------------------------------------------------------------

EDITLENS_KINDS = {
    "human_written": ("human", "human", 0),
    "ai_generated": ("machine", "machine", 1),
    "ai_edited": ("hybrid", "llm_revised_human", None),
}


def load_editlens(paths: Iterable[tuple[str, Path]]) -> Loaded:
    """EditLens: human texts, fully AI-written texts, and AI edits of the human texts.

    `edit_score` is the source's soft n-gram score: 0 for human text, 1 for generated text, and
    in between for an edit, graded by how much was changed.
    """
    out = Loaded()
    for split, path in paths:
        for record in pl.read_parquet(path).iter_rows(named=True):
            kind, provenance, label = EDITLENS_KINDS[record["text_type"]]
            out.add(
                Row(
                    f"editlens:{record['text_id']}",
                    f"editlens:{record['source']}:{record['source_id']}",
                    "editlens",
                    record["source"],
                    kind,
                    provenance,
                    record["text"],
                    label=label,
                    generator=None if kind == "human" else record["model"],
                    edit_score=record["soft_ngrams_score"],
                    flags=[f"split:{split}"],
                )
            )
    return out


def load_editlens_grammarly(path: Path) -> Loaded:
    """EditLens' Grammarly set: edited versions of human student essays, with the instruction given.

    The card does not say which model made the edits, so `generator` is empty.
    """
    out = Loaded()
    for record in pl.read_parquet(path).iter_rows(named=True):
        group = f"editlens_grammarly:{digest(record['source_text'])}"
        out.add(
            Row(
                f"{group}:source",
                group,
                "editlens_grammarly",
                "student_essay",
                "human",
                "human",
                record["source_text"],
                label=0,
            )
        )
        out.add(
            Row(
                f"{group}:{snake(record['edit_instructions'])}",
                group,
                "editlens_grammarly",
                "student_essay",
                "hybrid",
                "llm_revised_human",
                record["text"],
                flags=[f"instruction:{snake(record['edit_instructions'])}", "editor_unstated"],
            )
        )
    return out


# --- DetectRL-X --------------------------------------------------------------------------------

# Some human texts open with the task prompt the benchmark was built from.
DETECTRL_INSTRUCTION = re.compile(r"^\s*Given a document to generate the summary of the document\.\s*(?:Article:\s*)?")
GENERAL_STRATEGY = "general"


def detectrl_english_test(path: Path) -> Iterable[dict[str, Any]]:
    """Stream the English test rows out of a DetectRL-X file (a ~1.2 GB JSON array of all languages).

    Yields:
        Each English test row as the source gives it.

    """
    with path.open("rb") as handle:
        for item in ijson.items(handle, "item", use_float=True):
            if item["lang"] == "english" and item["split"] == "test":
                yield item


def load_detectrl_x(files: Iterable[tuple[str, Path]]) -> Loaded:
    """DetectRL-X, English test rows: human text, LLM text and LLM-refined human text.

    Only the `general` file is used whole. In a strategy file the transform is applied to the LLM
    text (character noise, paraphrase, back-translation, condensing, ...), so just that text is
    kept, as machine text flagged `evasion:<strategy>`: a stress test, not a hybrid.
    """
    out = Loaded()
    for strategy, path in files:
        for n, item in enumerate(detectrl_english_test(path)):
            domain, model = snake(item["domain"]), item["model"]
            group = f"detectrl_x:{digest(item['human_written_text'])}"
            base = f"detectrl_x:{strategy}:{n}"
            if strategy != GENERAL_STRATEGY:
                out.add(
                    Row(
                        f"{base}:machine",
                        group,
                        "detectrl_x",
                        domain,
                        "machine",
                        "machine",
                        item["llm_generated_text"],
                        label=1,
                        generator=model,
                        flags=[f"evasion:{strategy}"],
                    )
                )
                continue
            human = DETECTRL_INSTRUCTION.sub("", item["human_written_text"], count=1)
            flags = ["instruction_stripped"] if human != item["human_written_text"] else []
            out.add(Row(f"{base}:human", group, "detectrl_x", domain, "human", "human", human, label=0, flags=flags))
            out.add(
                Row(
                    f"{base}:machine",
                    group,
                    "detectrl_x",
                    domain,
                    "machine",
                    "machine",
                    item["llm_generated_text"],
                    label=1,
                    generator=model,
                )
            )
            out.add(
                Row(
                    f"{base}:refined",
                    group,
                    "detectrl_x",
                    domain,
                    "hybrid",
                    "llm_revised_human",
                    item["llm_refined_text"],
                    generator=model,
                )
            )
    return out


# --- WildAI-monthly (comparison with another tool) ---------------------------------------------

SOURCES_TOML = Path(__file__).resolve().parents[1] / "src" / "curation" / "sources.toml"
WILDAI_TRAINING_SOURCE = "wildai-web-pre-chatgpt"
WILDAI_PARTS = 4
WILDAI_MIN_CHARS = 300


def wildai_training_use(path: Path = SOURCES_TOML) -> tuple[frozenset[str], frozenset[str]]:
    """Return the months and page formats the training data already takes from WildAI-monthly.

    They are read from the curation config, so the comparison set cannot drift into data the model
    trains on: that would be a second test split, not a comparison.
    """
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    source = next(s for s in config["source"] if s["name"] == WILDAI_TRAINING_SOURCE)
    return frozenset(source["keep"]["month"]), frozenset(source["exclude"]["format"])


def load_wildai_monthly(
    parts: Iterable[Path],
    *,
    per_month: int,
    seed: int,
    training_months: frozenset[str],
    excluded_formats: frozenset[str],
) -> Loaded:
    """WildAI-monthly pages from months the training data does not use, with Pangram's verdicts.

    This is a comparison set, not an eval set: `reference_label` is Pangram's opinion (the draw is
    label-blind), so agreement with it measures agreement with Pangram, and `label` stays empty.
    `per_month` pages are taken per month by a seeded hash of the page id, so the draw is repeatable.
    """
    sample = (
        pl
        .scan_parquet(list(parts))
        .filter(~pl.col("month").is_in(list(training_months)) & ~pl.col("format").is_in(list(excluded_formats)))
        .filter(pl.col("text").str.len_chars() >= WILDAI_MIN_CHARS)
        .with_columns(pl.col("id").hash(seed).rank("ordinal").over("month").alias("_rank"))
        .filter(pl.col("_rank") <= per_month)
        .select("id", "month", "format", "pangram_label", "pangram_fraction_ai", "text")
        .sort("month", "id")
        .collect()
    )
    out = Loaded()
    for record in sample.iter_rows(named=True):
        out.add(
            Row(
                f"wildai_monthly:{record['id']}",
                f"wildai_monthly:{record['id']}",
                "wildai_monthly",
                snake(record["format"]),
                "unlabelled",
                "wild_web",
                record["text"],
                reference_label=record["pangram_label"],
                reference_ai_fraction=record["pangram_fraction_ai"],
                flags=[f"month:{record['month']}"],
            )
        )
    return out


# --- duplicates --------------------------------------------------------------------------------

PRIORITY = (
    "coauthor",
    "editlens",
    "editlens_grammarly",
    "roft",
    "beemo",
    "mixset",
    "apt_eval",
    "detectrl_x",
    "tweets",
    "seqxgpt",
)
"""When two datasets hold the same text, the one earlier here keeps it."""
PREFIX_CHARS = 200
"""Texts of the same kind that start alike for this many characters are near-duplicates."""


def normalise(text: str) -> str:
    """Lower-case with whitespace collapsed, as the curation guards compare texts."""
    return re.sub(r"\s+", " ", text.lower()).strip()


class Entry(NamedTuple):
    """One row with the dataset it came from and its normalised text."""

    dataset: str
    row: Row
    norm: str


def drop_conflicts(entries: list[Entry], by_text: dict[str, list[int]]) -> dict[int, str]:
    """Pick rows to drop because their text is both human and machine, or a hybrid equal to pure text."""
    drop: dict[int, str] = {}
    for members in by_text.values():
        kinds = {entries[at].row.kind for at in members}
        if {"human", "machine"} <= kinds:
            drop.update(dict.fromkeys(members, "label_conflict"))
        elif "hybrid" in kinds and kinds != {"hybrid"}:
            drop.update({at: "hybrid_identical_to_pure" for at in members if entries[at].row.kind == "hybrid"})
    return drop


def drop_repeats(
    entries: list[Entry], by_text: dict[str, list[int]], rank: dict[str, int], drop: dict[int, str]
) -> None:
    """Add exact repeats to `drop`; in each group the highest-priority dataset keeps its first row."""
    for members in by_text.values():
        alive = sorted((at for at in members if at not in drop), key=lambda at: (rank[entries[at].dataset], at))
        for at in alive[1:]:
            kept = entries[alive[0]].dataset
            drop[at] = "duplicate_within_dataset" if kept == entries[at].dataset else f"duplicate_of:{kept}"


def drop_shared_prefixes(entries: list[Entry], rank: dict[str, int], drop: dict[int, str]) -> None:
    """Add human or machine texts that start like one from a higher-priority dataset to `drop`."""
    candidates = [
        (at, entry)
        for at, entry in enumerate(entries)
        if at not in drop and entry.row.kind in {"human", "machine"} and len(entry.norm) >= PREFIX_CHARS
    ]
    best: dict[tuple[str, str], str] = {}
    for _, entry in candidates:
        key = (entry.row.kind, entry.norm[:PREFIX_CHARS])
        if key not in best or rank[entry.dataset] < rank[best[key]]:
            best[key] = entry.dataset
    for at, entry in candidates:
        winner = best[entry.row.kind, entry.norm[:PREFIX_CHARS]]
        if rank[entry.dataset] > rank[winner]:
            drop[at] = f"shared_prefix_with:{winner}"


def dedupe(loaded: dict[str, Loaded]) -> None:
    """Remove duplicates within and across datasets, as the curation guards do for training data.

    In order, comparing normalised text:

    * `label_conflict`: the same text is human in one place and machine in another; both go.
    * `hybrid_identical_to_pure`: a hybrid that equals a human or machine text is not a hybrid.
    * `duplicate_of:<dataset>`: an exact repeat; the dataset earlier in `PRIORITY` keeps it.
    * `shared_prefix_with:<dataset>`: a human or machine text whose first `PREFIX_CHARS`
      characters match one in a higher-priority dataset (a re-wrapped or lightly changed copy).

    Variants of one document inside a single dataset are kept (Beemo's edits, MixSet's revisions)
    unless they are exact repeats. Hybrids are compared exactly only: two datasets that polish the
    same original give different texts that start alike, and those graded variants are what the set measures.
    """
    rank = {name: PRIORITY.index(name) if name in PRIORITY else len(PRIORITY) for name in loaded}
    entries = [Entry(name, row, normalise(row.text)) for name, source in loaded.items() for row in source.rows]
    by_text: dict[str, list[int]] = {}
    for at, entry in enumerate(entries):
        by_text.setdefault(entry.norm, []).append(at)

    drop = drop_conflicts(entries, by_text)
    drop_repeats(entries, by_text, rank, drop)
    drop_shared_prefixes(entries, rank, drop)

    for source in loaded.values():
        source.rows = []
    for at, entry in enumerate(entries):
        if at in drop:
            loaded[entry.dataset].dropped[drop[at]] += 1
        else:
            loaded[entry.dataset].rows.append(entry.row)


# --- driver ------------------------------------------------------------------------------------


def hf_file(cache: Path, repo: str, filename: str) -> Path:
    """Download one file of a Hugging Face dataset into the cache (using `HF_TOKEN` if set)."""
    return Path(hf_hub_download(repo, filename, repo_type="dataset", cache_dir=cache / "hf"))


def coauthor_archive(cache: Path) -> Path:
    """Download the CoAuthor archive (a Google Drive file; this relies on its confirm link)."""
    target = cache / "coauthor.zip"
    if not target.exists():
        cache.mkdir(parents=True, exist_ok=True)
        # Download beside the target and rename, so an interrupted download is not taken for the archive next run.
        partial = target.with_suffix(".zip.part")
        urllib.request.urlretrieve(COAUTHOR_URL, partial)
        partial.replace(target)
    return target


def sources(
    cache: Path, detectrl_strategies: Iterable[str] = (GENERAL_STRATEGY,), *, wildai_per_month: int = 200, seed: int = 0
) -> dict[str, Callable[[], Loaded]]:
    """Return the loaders, keyed by dataset name; each downloads its files on first use."""
    editlens = "pangram/editlens_iclr"

    def wildai() -> Loaded:
        months, formats = wildai_training_use()
        parts = [
            hf_file(cache, "pangram/WildAI-monthly", f"monthly_sample/part-{i:05d}.parquet")
            for i in range(WILDAI_PARTS)
        ]
        return load_wildai_monthly(
            parts, per_month=wildai_per_month, seed=seed, training_months=months, excluded_formats=formats
        )

    return {
        "beemo": lambda: load_beemo(hf_file(cache, "toloka/beemo", "data/train-00000-of-00001.parquet")),
        "mixset": lambda: load_mixset(hf_file(cache, "ONE-Lab/MixSet", f"Mixset_{s}.json") for s in ("train", "test")),
        "roft": lambda: load_roft(hf_file(cache, "liamdugan/roft", "roft.csv")),
        "seqxgpt": lambda: load_seqxgpt(hf_file(cache, "TheItCrOw/SeqXGPT", "data/train-00000-of-00001.parquet")),
        "coauthor": lambda: load_coauthor(coauthor_archive(cache)),
        "apt_eval": lambda: load_apt_eval(
            hf_file(cache, "smksaha/apt-eval", "merged_apt_eval_dataset.csv"),
            hf_file(cache, "smksaha/apt-eval", "original.csv"),
        ),
        "tweets": lambda: load_tweets(hf_file(cache, "poseljacob/tweet-human-vs-ai-v5", "human_vs_ai_eval_v5.jsonl")),
        "editlens": lambda: load_editlens(
            (split, hf_file(cache, editlens, f"data/{split}-00000-of-00001.parquet"))
            for split in ("test", "test_enron", "test_llama")
        ),
        "editlens_grammarly": lambda: load_editlens_grammarly(
            hf_file(cache, "pangram/editlens_iclr_grammarly", "data/train-00000-of-00001.parquet")
        ),
        "detectrl_x": lambda: load_detectrl_x(
            (s, hf_file(cache, "WUJUNCHAO/DetectRL-X", f"Ternary/trinary_{s}_open.json")) for s in detectrl_strategies
        ),
        "wildai_monthly": wildai,
    }


def explain(error: Exception) -> str:
    """Say why a source could not be loaded, and what to do about it."""
    token = "HF_TOKEN is set" if os.environ.get("HF_TOKEN") else "HF_TOKEN is not set"
    if isinstance(error, GatedRepoError):
        return (
            f"gated dataset ({token}): accept its terms on its Hugging Face page, then provide an HF_TOKEN "
            f"of that account in the environment or a .env file ({error})"
        )
    if isinstance(error, RepositoryNotFoundError):
        return f"not found, or private to this token ({token}): {error}"
    if isinstance(error, HfHubHTTPError | URLError | OSError):
        return f"download failed, {type(error).__name__}: {error}"
    return f"{type(error).__name__}: {error}"


def summarise(loaded: Loaded) -> dict[str, object]:
    """Count rows for the manifest."""
    frame = pl.DataFrame([asdict(r) for r in loaded.rows], schema=SCHEMA)
    return {
        "rows": frame.height,
        "by_provenance": dict(sorted(Counter(r.provenance for r in loaded.rows).items())),
        "by_domain": dict(sorted(Counter(r.domain for r in loaded.rows).items())),
        "dropped": dict(sorted(loaded.dropped.items())),
        "flagged": dict(Counter(f.split(":")[0] for r in loaded.rows for f in r.flags)),
        "median_chars": frame["text"].str.len_chars().median(),
    }


def main() -> int:
    """Build the requested datasets and write one parquet each, plus a manifest.

    A source that cannot be loaded (a gated dataset without a token, no network, ...) is skipped
    with a warning that says why; `--strict` turns that into a failing exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, help="where downloads go (default: <out-dir>/raw)")
    parser.add_argument("--only", nargs="+", choices=sorted(sources(Path())), help="build just these datasets")
    parser.add_argument("--env-file", type=Path, help="a .env holding HF_TOKEN (default: the nearest one up from here)")
    parser.add_argument("--strict", action="store_true", help="exit non-zero if any source was skipped")
    parser.add_argument(
        "--detectrl-strategies",
        nargs="+",
        default=[GENERAL_STRATEGY],
        help="DetectRL-X strategy files to read, each ~1.2 GB; strategies other than `general` add stress-test machine text",
    )
    parser.add_argument(
        "--wildai-per-month",
        type=int,
        default=200,
        help="WildAI-monthly pages to draw from each month the training data does not use",
    )
    parser.add_argument("--seed", type=int, default=0, help="seed for the WildAI-monthly draw")
    args = parser.parse_args()
    load_dotenv(args.env_file.expanduser() if args.env_file else find_dotenv(usecwd=True))
    out_dir = args.out_dir.expanduser()
    cache = (args.cache_dir or out_dir / "raw").expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    loaded: dict[str, Loaded] = {}
    skipped: dict[str, str] = {}
    available = sources(cache, args.detectrl_strategies, wildai_per_month=args.wildai_per_month, seed=args.seed)
    for name, load in available.items():
        if args.only and name not in args.only:
            continue
        try:
            loaded[name] = load()
        except (HfHubHTTPError, URLError, OSError) as error:
            skipped[name] = explain(error)
            print(f"WARNING: skipped {name}: {skipped[name]}", file=sys.stderr)
    dedupe(loaded)

    manifest_path = out_dir / "MANIFEST.json"
    # A partial build (`--only`) adds to the manifest of the earlier ones instead of replacing it.
    manifest: dict[str, object] = (
        json.loads(manifest_path.read_text("utf-8")) if args.only and manifest_path.exists() else {}
    )
    for name, source in loaded.items():
        frame = pl.DataFrame([asdict(r) for r in source.rows], schema=SCHEMA)
        frame.write_parquet(out_dir / f"{name}.parquet")
        manifest[name] = summarise(source)
        print(f"{name}: {frame.height} rows")
    manifest["_skipped"] = skipped
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if skipped:
        print(
            f"WARNING: the set is incomplete, {len(skipped)} source(s) skipped: {', '.join(skipped)}", file=sys.stderr
        )
    return 1 if skipped and args.strict else 0


if __name__ == "__main__":
    sys.exit(main())
