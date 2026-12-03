# Hybrid human/AI eval sets

Text that is partly human and partly machine, for checking how a detector treats it. **Eval only:
none of this feeds training.** [`build_hybrid_eval.py`](build_hybrid_eval.py) downloads six public
sources and writes one parquet each plus a `MANIFEST.json` (row counts, what was dropped or repaired)
in a common schema (columns are listed at the top of the script):

```sh
uv run --script build_hybrid_eval.py --out-dir ~/src/scratch/is-it-slop-experiments/hybrid_eval
```

Every row has a `kind` (`human`, `machine`, `hybrid`) and a `provenance` saying how the hybrid came
about. A hybrid has no binary `label`. `ai_fraction` and `spans` (code-point offsets into `text`)
are set only where the source supports them.

## The sources

| Source | Where | Licence | Rows built | Hybrid kind | Granularity |
| --- | --- | --- | --- | --- | --- |
| Beemo | HF `toloka/beemo` | MIT | 19,637 | machine answer edited by an expert (2,184) or by GPT-4o / Llama-3.1-70B with 3 prompts (13,079) | document |
| MixSet | HF `ONE-Lab/MixSet` | none on the card; no source repo found | 4,215 | LLM-revised human (2,400), LLM-"humanized" machine (600), human-revised machine (564) | document, plus the operation used |
| RoFT | HF `liamdugan/roft` | MIT | 9,540 | human prefix, then machine continuation (8,154) | sentence boundary, so exact spans |
| CoAuthor | coauthor.stanford.edu (Google Drive archive) | none stated on the site (interface repo is MIT) | 1,447 | human writer with accepted GPT-3 suggestions (1,388) | character, rebuilt from keystroke logs |
| APT-Eval | HF `smksaha/apt-eval` | MIT | 14,950 | human text polished by 5 LLMs at graded strengths (14,650) | document, plus polishing strength |
| SeqXGPT (mirror) | HF `TheItCrOw/SeqXGPT` | none on the mirror (source repo is Apache-2.0) | 38,304 | none: whole-document human or AI | document |

- **Beemo** (2,187 prompts: Generation, Rewrite, Open QA, Summarize, Closed QA). The human texts are
  the No Robots answers. Short (median 478 human, 818 machine characters).
- **MixSet** (3,600 rows over blog, speech, news, email, game review, paper abstract and three QA
  sets). Short passages (median ~770 characters). The operation is in `flags` as `operation:<name>`.
  The labels are inferred from the category names and the `model` field (`Dolly` on the
  `*_humanize` and `MGT_*` rows, empty elsewhere, which I read as "the original is machine text");
  check them against the paper's Tables 2 and 3 before relying on them. The source's own `binary` label calls `*_humanize` outputs `HWT`; here they are hybrids.
- **RoFT** (Recipes, Short Stories, New York Times, Presidential Speeches; generators `gpt2`,
  `gpt2-xl`, `ctrl-*`, `davinci`, a `finetuned` model and a `baseline`, collected in 2021-22).
  27,614 annotations over 9,540 distinct documents; the repeats are dropped. A document is the
  human prompt sentences followed by the generated ones, and the boundary is where they meet.
  Many generations run past ten sentences and are cut to ten (flag `cut_to_10_sentences`, 5,527
  rows): that is my reading of how RoFT displays text, not something I could confirm. At least
  some generations from the older models are incoherent.
- **CoAuthor** (1,447 sessions on 20 prompts: 830 stories and 617 opinion pieces, domain `creative`
  or `argumentative`). Each session's event log is replayed to the final text, tagging
  every character as human (typed) or AI (an accepted GPT-3 suggestion). The study's own prompt is
  removed. 27.7% of all characters are AI; 1,210 sessions are at least 10% AI and 59 contain no
  accepted suggestion (labelled human). Median ~1,830 characters, the longest texts here.
- **APT-Eval** (blog, email, game review, news, paper abstract, speech): 300 human originals and
  14,650 polished versions. The release does not link a polished text to its original. Its human
  texts are the same 300 passages as MixSet's human originals, so do not pool the two as
  independent evidence.
- **SeqXGPT** is a third-party mirror and carries no span labels (`type` is `fulltext` for every
  row), so it is a legacy-generator check (GPT-2, GPT-J, GPT-Neo, GPT-3, LLaMA), not a hybrid set.
  Sentence-level labels exist only in the source repo, which I did not load.

## Format leaks found and what the build does about them

Shares are of rows in the built parquets.

| Source | Finding | Handling |
| --- | --- | --- |
| Beemo | LLM lead-ins ("Refined response:", "Here is the revised text:") on 2,142 machine or LLM-edited texts | stripped, flagged `preamble_stripped` |
| Beemo | machine answers are 1.7x longer than human ones, and have more list markers (24% vs 14%) and markdown (6.6% vs 0.1%) | kept; a length or formatting shortcut will inflate scores |
| Beemo | 46 edits identical to the machine text | dropped |
| Beemo | the `*_edits` columns are Python-repr strings, not lists | parsed with `ast.literal_eval` |
| MixSet | 36 revisions identical to their original | dropped |
| SeqXGPT | HTML tags in 9.7% of human texts vs 4.5% of machine; Windows paths in `source`; 49 texts with HTML entities | kept; entities flagged |
| RoFT | sentences are stored joined by `_SEP_` | re-joined with a space |
| CoAuthor | AI-inserted text often starts with a newline (the model's paragraph break) | kept inside the AI span |
| APT-Eval / MixSet | the same 300 human originals | noted, not removed |

The model's cleaner (HTML entities, markdown, whitespace) runs at inference, so the text is not
cleaned beyond the repairs above.

## Other sources

Checked on the Hugging Face API and not loaded:

- `pangram/editlens_iclr`: 81k texts with a cosine and a soft-n-gram score against their
  `source_text`, so a graded measure of how much was edited. The closest match to what this set
  is for. Gated (auto-approved, needs an HF login) and its access form requires non-commercial use
  only; the card has no description, so what produced the edits is unconfirmed.
- `WUJUNCHAO/DetectRL-X` (MIT): multilingual (8 languages, 4 LLMs, 11+ rewriting strategies such as
  paraphrase, back-translation and character edits). Its ternary subset has an "LLM-refined"
  class. The edits are automatic, so it is a robustness set, not a human-edited one.

Already in `sources.toml`, so not new held-out eval: MAGE, RAID, HC3, M4GT, the Ghostbuster sets.

From memory and not verified here: M4GT-Bench has a boundary-detection task, and LLM-DetectAIve
separates machine-written, human-written, machine-polished and humanized text. The Hugging Face IDs I
guessed for them do not exist, so they would come from their GitHub releases.
