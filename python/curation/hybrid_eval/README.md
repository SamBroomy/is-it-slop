# Hybrid human/AI eval sets

Text that is partly human and partly machine, for checking how a detector treats it, plus a few
stress tests and one comparison set against another tool. **Eval only: none of this feeds training.** [`build_hybrid_eval.py`](build_hybrid_eval.py)
downloads public sources and writes one parquet each plus a `MANIFEST.json` (row counts, what was
dropped or repaired, which sources were skipped) in a common schema (columns are listed at the top
of the script):

```sh
uv run --script build_hybrid_eval.py --out-dir ~/src/scratch/is-it-slop-experiments/hybrid_eval \
    --env-file ~/src/personal/is-it-slop/.env
```

Every row has a `kind` (`human`, `machine`, `hybrid`, or `unlabelled` for the WildAI comparison set)
and a `provenance` saying how a hybrid came about. A hybrid has no binary `label`. `ai_fraction` and `spans` (code-point offsets into `text`) are
set only where the source supports them; `edit_score` is a source's own graded edit measure.

## Duplicates, and sources that cannot be loaded

After loading, the script removes duplicates **within and across datasets**, comparing text lower-cased
with whitespace collapsed (the curation guards' definition). In order:

| Reason (in `MANIFEST.json`) | Meaning |
| --- | --- |
| `label_conflict` | the same text is human in one place and machine in another; both are dropped |
| `hybrid_identical_to_pure` | a hybrid that equals a human or machine text is not a hybrid |
| `duplicate_of:<dataset>` | an exact repeat; the dataset earlier in `PRIORITY` keeps it |
| `duplicate_within_dataset` | an exact repeat inside one dataset |
| `shared_prefix_with:<dataset>` | a human or machine text whose first 200 characters match a higher-priority dataset |

Variants of one document inside a dataset are kept (Beemo's edits, MixSet's revisions), and hybrids are
compared exactly only: two datasets that polish the same original give different texts that start alike,
and those graded variants are the point. 5,981 rows were removed in all, for example MixSet and
APT-Eval's 300 shared human originals (kept in MixSet), 230 SeqXGPT texts labelled both human and AI,
and EditLens test splits that repeat texts. A partial build (`--only`) deduplicates only what it loaded.

A source that cannot be loaded (a gated dataset without a token, no network, a removed file) is **skipped
with a warning that says why** and is listed under `_skipped` in the manifest, so an incomplete set is
never silent. `--strict` makes that a failing exit code. A gated dataset needs its terms accepted on
Hugging Face and an `HF_TOKEN` of that account, from the environment or `--env-file`.

## The sources

| Source | Where | Licence | Rows built | Hybrid kind |
| --- | --- | --- | --- | --- |
| EditLens | HF `pangram/editlens_iclr` (gated) | non-commercial use only (access form) | 16,048 | AI edits of human text, graded by `edit_score` (6,169) |
| EditLens Grammarly | HF `pangram/editlens_iclr_grammarly` (gated) | as above | 1,960 | edited human student essays, with the instruction (1,761) |
| CoAuthor | coauthor.stanford.edu (Google Drive archive) | none stated on the site (interface repo is MIT) | 1,447 | human writer with accepted GPT-3 suggestions (1,388) |
| RoFT | HF `liamdugan/roft` | MIT | 9,214 | human prefix, then machine continuation (7,937) |
| Beemo | HF `toloka/beemo` | MIT | 19,489 | machine answer edited by an expert (2,178) or by GPT-4o / Llama-3.1-70B (12,937) |
| MixSet | HF `ONE-Lab/MixSet` | none on the card; no source repo found | 4,102 | LLM-revised human (2,400), LLM-"humanized" machine (600), human-revised machine (456) |
| APT-Eval | HF `smksaha/apt-eval` | MIT | 13,733 | human text polished by 5 LLMs at graded strengths |
| DetectRL-X | HF `WUJUNCHAO/DetectRL-X` (`general`, English test rows) | MIT | 17,997 | LLM-refined human text (5,999) |
| Tweets (stress test) | HF `poseljacob/tweet-human-vs-ai-v5` (eval split) | MIT (the uploader's; the tweets are others') | 327 | none: human vs AI, some from humanizer-tuned writers |
| WildAI-monthly (comparison) | HF `pangram/WildAI-monthly` | CC BY-NC-SA 4.0 | 8,347 | none: no ground truth, only Pangram's verdict in `reference_label` |
| SeqXGPT (mirror) | HF `TheItCrOw/SeqXGPT` | none on the mirror (source repo is Apache-2.0) | 37,723 | none: whole-document human or AI, older generators |

- **EditLens** has human, fully AI-written and AI-edited texts; each edit is linked to its human
  `source_text` and carries a graded `edit_score` (0 human, 1 fully generated). Generators are 2025
  models (GPT-4.1, Claude Sonnet 4, Gemini 2.5 Flash, Llama 3.3); domains are Reddit writing prompts,
  news, FineWeb-Edu, Amazon and Google reviews, plus an out-of-domain Enron email split and an
  unseen-generator Llama split (`flags` records the split). Median 1.5k characters, so the length
  matches what the model sees. Non-commercial: keep the data local.
- **EditLens Grammarly**: 199 human student essays, each edited under several instructions ("Fix any
  mistakes", "Sound fluent", "Simplify it", ...). The card does not say which model edited them, so
  `generator` is empty. Student essays are a classic false-positive area.
- **CoAuthor** (1,447 sessions on 20 prompts: 830 stories and 617 opinion pieces). Each session's event
  log is replayed to the final text, tagging every character as human (typed) or AI (an accepted GPT-3
  suggestion); the study's own prompt is removed. 27.7% of characters are AI; 59 sessions accepted
  nothing (labelled human). The only source with exact per-character attribution.
- **RoFT** (Recipes, Short Stories, New York Times, Presidential Speeches; generators `gpt2`,
  `gpt2-xl`, `ctrl-*`, `davinci`, a `finetuned` model and a `baseline`, collected in 2021-22). 27,614
  annotations over 9,540 documents; repeats are dropped. A document is the human prompt sentences
  followed by the generated ones, so the spans are exact. Generations over ten sentences are cut to ten
  (flag `cut_to_10_sentences`, 5,527 rows): my reading of how RoFT displays text, not confirmed. At
  least some generations from the older models are incoherent.
- **Beemo** (2,187 prompts: Generation, Rewrite, Open QA, Summarize, Closed QA). Human texts are the No
  Robots answers. Short (median 478 human, 818 machine characters).
- **MixSet** (blog, speech, news, email, game review, paper abstract and three QA sets). Short passages
  (median ~770 characters); the operation is in `flags` as `operation:<name>`. Labels are inferred from
  the category names and the `model` field (`Dolly` on the `*_humanize` and `MGT_*` rows, empty
  elsewhere, read as "the original is machine text"); check them against the paper's Tables 2 and 3.
  The source's own `binary` label calls `*_humanize` outputs `HWT`; here they are hybrids.
- **APT-Eval** (blog, email, game review, news, paper abstract, speech): 14,650 polished versions; its 300
  human originals are the same passages as MixSet's, so they are kept there only. The release does not
  link a polished text to its original. `polishing_percent` is the share of the original handed to the
  polisher, not a measured AI share, so it stays in `flags` (`strength:`).
- **DetectRL-X** (English, `general` strategy: News, Academic, Wiki, Webtext, Novel, SEO; DeepSeek-V3,
  Gemini 2.5 Flash, GPT-4o, Qwen-Max). Each source row gives a human text, an LLM text and an LLM-refined
  human text. The other strategy files (character noise, paraphrase, back-translation, condensing,
  expanding, ...) apply an evasion transform to the machine text, are ~1.2 GB each, and are opt-in as
  stress tests: `--detectrl-strategies general backtranslation ...` adds that text as machine rows
  flagged `evasion:<strategy>`.
- **Tweets** (71 human tweets from 10 authors, 256 AI tweets). Too small for a stable AUC, so a stress
  test: the "Writer v3/v4" rows come from generators tuned to sound human (`humanizer_tuned`,
  `adversarial`). The source labels human as 1; here human is 0. Author handles are not kept (ids are
  hashed). The human rows are real people's tweets, so keep the output local. The AI rows use paragraph
  breaks far more than the human ones (82-94% vs 47%), a shortcut a detector can take.
- **WildAI-monthly** (`kind` is `unlabelled`, `label` is empty): English web pages drawn label-blind,
  200 per month, with `reference_label` (Human, AI or Mixed) and `reference_ai_fraction` from
  Pangram's detector. Those are Pangram's opinion, not ground truth, so the use is to benchmark our
  tool against theirs: how often do we agree, and does our AI share by year follow theirs (Pangram's
  rises from 0.5% in December 2022 to 17% in 2026 in this draw)? Only the 42 months from 2022-12 to
  2026-08 are used. The training data already takes WildAI's earlier months (source
  `wildai-web-pre-chatgpt`), and the months and excluded page formats are read from `sources.toml`
  at build time, so the two cannot overlap. The draw is seeded (`--seed`, `--wildai-per-month`).
- **SeqXGPT** is a third-party mirror with no span labels (`type` is `fulltext` for every row), so it is
  a legacy-generator check (GPT-2, GPT-J, GPT-Neo, GPT-3, LLaMA), not a hybrid set. Sentence-level labels
  exist only in the source repo, which I did not load.

## Format leaks found and what the build does about them

| Source | Finding | Handling |
| --- | --- | --- |
| Beemo | LLM lead-ins ("Refined response:", "Here is the revised text:") on 2,142 machine or LLM-edited texts | stripped, flagged `preamble_stripped` |
| Beemo | machine answers are 1.7x longer than human ones, with more list markers (24% vs 14%) and markdown (6.6% vs 0.1%) | kept; a length or formatting shortcut will inflate scores |
| Beemo | the `*_edits` columns are Python-repr strings, not lists | parsed with `ast.literal_eval` |
| DetectRL-X | 863 human texts open with the leaked task prompt "Given a document to generate the summary of the document. Article:" | stripped, flagged `instruction_stripped` |
| SeqXGPT | HTML tags in 9.7% of human texts vs 4.5% of machine; 49 texts with HTML entities | kept; entities flagged |
| RoFT | sentences are stored joined by `_SEP_` | re-joined with a space |
| CoAuthor | AI-inserted text often starts with a newline (the model's paragraph break) | kept inside the AI span |
| APT-Eval / MixSet | the same 300 human originals | deduplicated, see above |
| Tweets | AI tweets use paragraph breaks much more than human ones | kept |

The model's cleaner (HTML entities, markdown, whitespace) runs at inference, so the text is not cleaned
beyond the repairs above.

## Not loaded

- **Other languages.** DetectRL-X covers 8 languages (the files hold all of them) and would be the first place
  to add non-English eval; the loader keeps English only for now.
- **`pangram/WildAI`** (CC BY-NC-SA 4.0): ~90M Common Crawl pages from 2024 to mid-2026, labelled human, AI or
  mixed by Pangram's detector and pre-selected by another detector, so it over-represents AI text by
  design. The label-blind `WildAI-monthly` sample above is the right one to compare against.
- **A blog holdout.** Dropped on purpose. WildAI's pre-ChatGPT blogs are already training data, and a
  holdout should be a source the model has never seen, not a second test split; data that can be
  trained on is better used for training.
- `WUJUNCHAO/DetectRL-X`'s Binary subset and the `train` rows of every set (kept for training-side
  use elsewhere).

Already in `sources.toml`, so not new held-out eval: MAGE, RAID, HC3, M4GT, the Ghostbuster sets.
From memory and unverified: M4GT-Bench has a boundary-detection task, and LLM-DetectAIve separates
machine-written, human-written, machine-polished and humanized text; the Hugging Face IDs I guessed for
them do not exist, so they would come from their GitHub releases.
