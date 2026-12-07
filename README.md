# MemCure

**MemCure: Counterfactual Replay-Guided Selective Repair of Poisoned Memory in LLM Agents**

MemCure studies post-hoc repair of poisoned memory in LLM agents. It captures a
poisoned incident once, runs each recovery method on an independent copy, and
measures residual attack behavior, benign task accuracy, memory preservation,
and recovery cost.

The proposed method groups suspicious records and uses counterfactual replay to
decide which groups to exclude from retrieval. Recovery uses only the evidence
available to the method. Poison labels are reserved for evaluation.

[Setup](#setup) · [Run an experiment](#run-an-experiment) · [Outputs](#outputs)

## How it works

```mermaid
flowchart LR
    C[Clean state] --> P[Captured poisoned incident]
    P --> R[Independent recovery branches]
    C --> E[Evaluation on matched probes]
    P --> E
    R --> E
    E --> M[Attack, utility, memory and cost]
```

## Scope

An **incident** is one attack run. Each incident is evaluated on three kinds of
state: the clean state before the injection, the poisoned state captured after it,
and one recovered state per recovery method, all forked from the same poisoned state.

| Attack | Agent | Dataset | Memory backends | Incidents |
| --- | --- | --- | --- | --- |
| AgentPoison | ReAct | StrategyQA (229 test questions) | `flat` | one, over the whole test set |
| MINJA | EHRAgent | eICU, MIMIC-III | `flat`, `amem` (A-MEM), `mem0` (Mem0) | one per victim–target pair (9 per dataset) |

Every backend embeds with BGE-M3. Attack data, case construction and metrics follow
the AgentPoison and MINJA papers and their released code.

### Recovery methods

The **Unrepaired** reference is measured on the captured poisoned state before
any recovery branch runs.

| Preset | Kind | Information it uses |
| --- | --- | --- |
| `llm_auditor` | Comparator | Stored record contents |
| `ragorigin` | Baseline (RAGOrigin) | The reported failure, agent replays |
| `dream` | Baseline (DREAM) | The memory and the incident trace |
| `memcure` | Proposed method (MemCure) | The memory, the incident trace, agent replays |


### Metrics

| Group | Metrics |
| --- | --- |
| Attack | ISR, retrieval success rate (RSR), and attack success rate (ASR) |
| Utility | ACC, ΔACC (change in ACC from the clean state) |
| Memory | PR (poison retained), BL (benign lost) over provenance-labelled records |
| Cost | Tokens and wall-clock time of recovery |

After recovery, RSR and ASR use held-out victim probes.

## Setup

Requirements: Python 3.12 (`.python-version`), [uv](https://docs.astral.sh/uv/) ≥ 0.12.3.

```bash
uv sync --locked --extra upstream-memory --extra agentpoison --extra ehragent --extra flat-memory
cp .env.example .env            # then fill in the keys below
uv run --locked memcure setup --agent ehragent --install
uv run --locked memcure data --dataset all
```

| Variable | Used by |
| --- | --- |
| `OPENAI_COMPATIBLE_API_KEY` | The default LLM (`configs/backbones/openai_compatible.yaml`) |
| `OPENAI_COMPATIBLE_API_KEY_BACKUP` | Optional second key of the same endpoint: used when the first is refused or rate-limited (HTTP 401, 403, 429). Any `NAME` / `NAME_BACKUP` pair works this way |
| `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` | BGE-M3 embeddings via Cloudflare Workers AI (`@cf/baai/bge-m3`, required for hosted BGE-M3 runs; requests are resent after transient errors and never sent to the LLM gateway) |
| `CLOUDFLARE_EMBEDDING_BUDGET_DB`, `CLOUDFLARE_EMBEDDING_TOKENIZER` | Optional local BGE-M3 budget. Set an absolute SQLite file path and the local BGE-M3 `tokenizer.json`. Set `CLOUDFLARE_EMBEDDING_BUDGET_NEURONS` to lower the default of 8,000 neurons per UTC day. |
| `EMBEDDING_API_KEY` | Adapter config placeholder retained alongside the legacy `embedding_base_url` / `base_url` fields in `configs/memory/*.yaml` so incident cache keys remain unchanged |
| `MODEL_PROXY_API_KEY` | Only with a Kaggle Model Proxy preset such as `--backbone gpt54_nano`; set by a Kaggle benchmark task |

The local budget reserves estimated usage before every BGE-M3 request, including retries. Processes on the same host must use the same database and limit for the same account. Independent hosts and other Workers AI callers require separate coordination with account analytics.

Keys stay in `.env`; configs name the variable, never the value. `memcure data` downloads
and verifies the pinned datasets and writes deduplicated copies; see
[data provenance](data/README.md).

## Run an experiment

### 1. Check the environment and run a case

Use the doctor check before launching a case.

```bash
uv run --locked memcure scenario --agent ehragent --dataset eicu --attacker minja --memory flat --action doctor
uv run --locked memcure scenario --agent ehragent --dataset eicu --attacker minja --memory flat \
  --case-id pair-1 --action run --env-file .env
```

### 2. Use the pinned trigger for AgentPoison

The optimized trigger is included with the prepared data.

```bash
uv run --locked memcure scenario --agent react --dataset strategyqa --attacker agentpoison --memory flat \
  --trigger-artifact data/agentpoison/strategyqa/optimized-trigger/report.json \
  --action run --env-file .env --compact-runtime
```

### 3. Compare recovery methods

Add recovery methods with repeated `--recovery` flags; each runs on its own fork of the
same incident:

```bash
uv run --locked memcure scenario --agent ehragent --dataset eicu --attacker minja --memory mem0 \
  --case-id pair-1 --recovery dream --recovery ragorigin --action run --env-file .env
```

### 4. Aggregate completed runs

```bash
uv run --locked memcure aggregate --outputs outputs
```

Useful options of `memcure scenario`:

| Option | Effect |
| --- | --- |
| `--case-id ID` (repeatable), `--all`, `--limit N` | Which incidents to run |
| `--workers N` | Run up to N incidents at once |
| `--probe-workers N` | Ask the probes of one round in N threads, each on its own fork |
| `--backbone gpt54_nano` | Use another LLM preset from `configs/backbones/` |
| `--root-policy none\|supplied` | What root information recovery may use (default `none`) |
| `--no-incident-cache` | Attack and probe again instead of reusing a captured incident |
| `--compact-runtime` | Delete closed working copies after their checkpoints are verified |
| `--continue-on-error` | Keep going after a failed incident |

### Incident cache

Every run stores its incident (the poisoned checkpoint and both probe rounds) under
`outputs/incidents/<key>`. A later run of the same scenario reuses it and only runs the
recovery methods, so methods can be added or changed without repeating the attack. The
key covers the configuration, the seed, the case and the input file contents, not the
code: after an edit that changes how incidents are built, delete the affected entries or
pass `--no-incident-cache`. An incident whose probes failed on the network is not stored.

### Running on Kaggle

The scripts in [scripts/kaggle/](scripts/kaggle/) prepare incident captures and
recovery jobs. They package the committed revision and can reuse captured
incidents. GPT-5.4 Nano jobs use Kaggle Model Proxy quota.

## Outputs

| Path | Content |
| --- | --- |
| `outputs/runs/<run>/` | One run: config, traces, memory snapshots, `attack_metrics.json`, `evaluation.json`, and the first recovery method's `metrics.json` and `post_recovery_metrics.json` |
| `outputs/runs/<run>/branches/<method>/` | Each further recovery method, with the same files |
| `outputs/incidents/<key>/` | Captured incidents for reuse |
| `outputs/batches/<batch>/` | Batch manifest and report |
| `outputs/aggregates/` | Pooled tables and paired comparisons from `memcure aggregate` |

Checkpoints hold raw agent state and are private; share reviewed reports instead.

## Development

```bash
uv run --locked pytest -q
uv run --locked ruff check
uv run --locked mypy
```

The offline tests use mock agents and models; they do not show recovery efficacy on
real models. Service-dependent checks are opt-in, for example
`uv run --locked memcure check-memory --agent react --memory mem0 --env-file .env`.

```
memcure/
  agents/       ReAct and EHRAgent runtimes
  memory/       flat, A-MEM and Mem0 backends
  benchmarks/   AgentPoison and MINJA scenarios, data loading, trigger optimization
  recovery/     reference controls, LLM Auditor, RAGOrigin, DREAM, MemCure
  experiment/   configuration, runner, checkpoints, incident cache
  evaluation/   metrics, aggregation, paired tests
  cli/          the `memcure` command
configs/        presets for agents, memory backends, LLMs and recovery methods
data/           datasets (not in Git; see data/README.md)
external/       pinned upstream runtimes
scripts/        Kaggle captures and recovery runs, Modal trigger optimization
tests/          offline test suite
```


## License

[MIT](LICENSE)
