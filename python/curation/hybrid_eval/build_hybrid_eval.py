# /// script
# requires-python = ">=3.12"
# dependencies = ["polars==2.2.0", "huggingface-hub>=2.4.0"]
# ///
"""Build eval-only parquets of human/AI hybrid text from six public sources.

Nothing here feeds training: the output is a local offline check of how a detector treats text that
is partly human and partly machine. See `README.md` in this folder for the audit of each source.

    uv run --script build_hybrid_eval.py --out-dir ~/src/scratch/is-it-slop-experiments/hybrid_eval

Every row of every output file has the same columns:

    id, group    stable row id, and an id shared by all variants of one source document
    dataset      beemo | mixset | roft | seqxgpt | coauthor | apt_eval
    domain       the source's own genre or task label
    kind         human | machine | hybrid
    provenance   how the text came about (human, machine, human_edited_machine, llm_edited_machine,
                 llm_revised_human, human_prefix_machine_suffix, human_with_ai_suggestions)
    label        0 human, 1 machine, null for hybrid (a hybrid has no single binary label)
    ai_fraction  share of characters written by a model, where the source says (null if unknown)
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
import re
import urllib.request
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

import polars as pl
from huggingface_hub import hf_hub_download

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


# --- driver ------------------------------------------------------------------------------------


def hf_file(cache: Path, repo: str, filename: str) -> Path:
    """Download one file of a Hugging Face dataset into the cache."""
    return Path(hf_hub_download(repo, filename, repo_type="dataset", cache_dir=cache / "hf"))


def coauthor_archive(cache: Path) -> Path:
    """Download the CoAuthor archive (a Google Drive file; this relies on its confirm link)."""
    target = cache / "coauthor.zip"
    if not target.exists():
        cache.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(COAUTHOR_URL, target)
    return target


def sources(cache: Path) -> dict[str, Callable[[], Loaded]]:
    """Return the loaders, keyed by dataset name; each downloads its files on first use."""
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
    }


def summarise(loaded: Loaded) -> dict[str, object]:
    """Count rows for the manifest."""
    frame = pl.DataFrame([asdict(r) for r in loaded.rows], schema=SCHEMA)
    return {
        "rows": frame.height,
        "by_provenance": dict(sorted(Counter(r.provenance for r in loaded.rows).items())),
        "by_domain": dict(sorted(Counter(r.domain for r in loaded.rows).items())),
        "dropped": dict(loaded.dropped),
        "flagged": dict(Counter(f.split(":")[0] for r in loaded.rows for f in r.flags)),
        "median_chars": frame["text"].str.len_chars().median(),
    }


def main() -> None:
    """Build the requested datasets and write one parquet each, plus a manifest."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, help="where downloads go (default: <out-dir>/raw)")
    parser.add_argument("--only", nargs="+", choices=sorted(sources(Path())), help="build just these datasets")
    args = parser.parse_args()
    out_dir = args.out_dir.expanduser()
    cache = (args.cache_dir or out_dir / "raw").expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, object] = {}
    for name, load in sources(cache).items():
        if args.only and name not in args.only:
            continue
        loaded = load()
        frame = pl.DataFrame([asdict(r) for r in loaded.rows], schema=SCHEMA)
        frame.write_parquet(out_dir / f"{name}.parquet")
        manifest[name] = summarise(loaded)
        print(f"{name}: {frame.height} rows")
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
