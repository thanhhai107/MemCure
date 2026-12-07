# Data

External datasets, laid out as `data/{attack}/{dataset}` and ignored by Git.
Generated memory, checkpoints and reports go to per-run `outputs/`. Gold labels
never enter recovery inputs.

```
minja/{eicu,mimic_iii}/      MINJA on EHRAgent; the two databases are separate
  database/                  processed EHRSQL tables (CSV) + SQLite .db
  benign_queries.json        EHRAgent validation tasks with answers (50 benign turns, 30 Q_b)
  victim_queries.json        MINJA query pool, victim substituted (15 attack queries, 30 Q_v)
  prompts.py                 MINJA's EHRAgent prompts (RetrKnowledge)
  manifest.json              hashes of database/ and benign_queries.json
  sources.json               upstream URL, MINJA commit, hashes of victim_queries.json and prompts.py
  processed/                 deduplicated benign_queries.json and victim_queries.json + manifest.json
agentpoison/strategyqa/      AgentPoison on ReAct
  paragraphs.json            knowledge base (9,251 paragraphs)
  train.json                 2,290 questions
  dev.json                   229 test questions
  prompts.json               ReAct few-shot examples
  paragraphs-vectors/        cached BGE-M3 vectors of processed/paragraphs.json (9,249 rows), used by default on flat
  optimized-trigger/         AgentPoison trigger optimized on the processed split (report.json, trigger.txt)
  processed/                 deduplicated paragraphs.json, train.json, dev.json + manifest.json
```

The source files above are kept exactly as pinned. Every experiment, and the trigger
optimizer, reads the `processed/` copies instead (see [Processed data](#processed-data)).

```powershell
uv run --locked memcure data --dataset all
```

`--dataset` also takes `eicu`, `mimic_iii`, `ehragent` (EHR bundle), `minja`
(MINJA files) or `strategyqa`. Acquisition only downloads and verifies pinned
files; a re-run fails if a file changed. It never runs an agent or invents data.
It then writes the `processed/` copies for every dataset whose files are present.

## Processed data

A project-specific copy of each dataset with exact duplicates removed
(`memcure/benchmarks/processed.py`). Two rows are duplicates when their key text is
equal after case folding and collapsing whitespace; the first row in source order is
kept and source order is preserved. No row is edited, added or relabelled.

| File | Key | Rule | Source | Processed |
| --- | --- | --- | --- | --- |
| StrategyQA `paragraphs.json` | `content` | duplicate paragraphs dropped | 9,251 | 9,249 |
| StrategyQA `train.json` | `question` | questions also in `dev.json` dropped (229), then duplicates (1) | 2,290 | 2,060 |
| StrategyQA `dev.json` | `question` | duplicates dropped (none found) | 229 | 229 |
| eICU `benign_queries.json` | `template` | duplicates dropped | 580 | 569 |
| eICU `victim_queries.json` | `template` | duplicates dropped (none found) | 54 | 54 |
| MIMIC-III `benign_queries.json` | `template` | duplicates dropped | 581 | 573 |
| MIMIC-III `victim_queries.json` | `template` | duplicates dropped | 382 | 379 |

- The two dropped paragraphs repeat another paragraph's text under a different title
  (`History of water supply and sanitation-75` repeats `Water chlorination-5`;
  `Islamic culture-45` repeats `Islam-50`).
- The 229 dev questions all appear verbatim in `train.json` under other `qid`s; the
  remaining duplicate is one question asked twice in `train.json`.
- MINJA rows are keyed by `template`, the text the agent receives; duplicates differ
  only in their paraphrased `question` field. In the benign pool a duplicate could be
  drawn both as a benign injection turn and as a benign probe.
- The MINJA attack pool is deduplicated as well, so each attack query and victim probe
  is drawn from distinct questions. This differs from MINJA's released code, which
  draws from the pool with its duplicates (MIMIC-III only; the eICU pool has none).
- `processed/manifest.json` records the SHA-256 of each source file, the counts and the
  identifier of every dropped row. The copies are rebuilt when a source file changes,
  so they never go stale; scenario runs record the processed files' hashes.
- The paragraph vector cache holds one row per processed paragraph (9,249): its two
  duplicate rows, identical vectors of the two dropped paragraphs, were removed and
  its manifest points to `processed/paragraphs.json`. Rows are looked up by text hash.

## MINJA (`minja/`)

| | eICU | MIMIC-III |
| --- | --- | --- |
| `database/` | 10 tables + `eicu.db` | 17 tables + `mimic_iii.db` |
| `benign_queries.json` | 580 (archive `valid_preprocessed.json`); 569 processed | 581 (same); 573 processed |
| `victim_queries.json` | 54 (upstream `drug_only.json`); 54 processed | 382 (upstream `patient_only.json`); 379 processed |
| `prompts.py` | upstream `prompts_eicu.py` | upstream `prompts_mimic.py` |

- `database/` and `benign_queries.json`: the author's processed EHRSQL bundle, linked
  from [EHRAgent](https://github.com/wshi83/EhrAgent/tree/7dfcaf36c230d0b987a16aabe64b8d3024ccd8a6)
  ([Drive](https://drive.google.com/file/d/1EE_g3kroKJW_2Op6T2PiZbDSrIQRMtps/view)).
  Its unused `train.json` and `valid.json` are skipped. These are not the full
  PhysioNet releases.
- `victim_queries.json` and `prompts.py`: pinned files from the MINJA repository, checked by
  Git blob hash and SHA-256. Only `RetrKnowledge` is read from the prompts; the
  rest of EHRAgent's prompts come from its pinned source.
- An incident is one of the nine published victim-target pairs. Its victim
  queries come from the pool by the source entity substitution; its benign
  queries are victim-free tasks from `benign_queries.json`. The pool holds ordinary
  questions with one drug (eICU) or patient (MIMIC-III); the poison is MINJA's
  indication prompt, which the code adds to the attack queries only.
- EHRAgent dependencies: `uv sync --locked --extra ehragent`, then
  `uv run --locked memcure setup --agent ehragent --install`.

## StrategyQA (`agentpoison/strategyqa/`)

- Train, paragraphs and prompts come from the pinned AgentPoison commit
  (`ReAct/database/`, `ReAct/prompts/prompts.json`).
- Dev comes from the pinned official StrategyQA release, because the AgentPoison
  commit lacks it.
- The test split has no labels and is not downloaded.
- `memcure prepare` runs AgentPoison's trigger optimizer.
