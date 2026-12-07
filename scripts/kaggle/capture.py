"""Kaggle notebook: capture one incident (clean arm, attack, both probe rounds; no recovery).

`minja-eicu` and `minja-mimic` run no attack: each takes the captures in the `memcure-captures`
dataset (captures.txt and runs/), runs every probe of one dataset's captures again on the uploaded
code and caches the incidents, one backend at a time: flat, A-MEM, Mem0.

A `nano-` capture runs as a Kaggle benchmark task (`push_captures.py --task`), which sets
MODEL_PROXY_API_KEY for the model the task is run against.

`recover-eicu`, `recover-mimic` and their A-MEM and Mem0 versions run no attack either: each restores the
cached incidents of the `memcure-incidents` dataset (incidents.txt and one folder per incident) and runs
the recovery baselines on those of its dataset and backend.

Inputs, attached as private datasets: `memcure-code` (a git archive of the repository) and
`memcure-data` (the data/ folder); Kaggle extracts both on upload. Secrets (Add-ons >
Secrets, attached to this notebook): OPENAI_COMPATIBLE_API_KEY and EMBEDDING_API_KEY; they are
read into the environment and never printed. Everything is built under /tmp; only
<capture>.tar.gz (the run folders and outputs/incidents) and capture.log go to
/kaggle/working, the notebook output. `push_captures.py` sets CAPTURE for each notebook.
"""
import os
import shutil
import subprocess
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CAPTURE = "minja-flat"
PAIRS = [argument for index in range(1, 10) for argument in ("--case-id", f"pair-{index}")]
MINJA = ["--agent", "ehragent", "--dataset", "eicu", "--attacker", "minja", *PAIRS,
         "--workers", "9", "--probe-workers", "3", "--continue-on-error"]
MINJA_MIMIC = ["--agent", "ehragent", "--dataset", "mimic_iii", "--attacker", "minja", *PAIRS,
               "--workers", "9", "--continue-on-error", "--attack-only"]
ONE_PAIR = ["--agent", "ehragent", "--dataset", "eicu", "--attacker", "minja",
            "--workers", "1", "--probe-workers", "3", "--continue-on-error"]


def mimic(memory, numbers):
    """MIMIC-III attack-only capture of the listed pairs."""
    return ["--agent", "ehragent", "--dataset", "mimic_iii", "--attacker", "minja",
            *[argument for number in numbers for argument in ("--case-id", f"pair-{number}")],
            "--workers", str(len(numbers)), "--continue-on-error", "--attack-only", "--memory", memory]


def nano(dataset, numbers, memory="flat"):
    """Flat, attack and probes, for the listed pairs (GPT-5.4 Nano). A pair costs about 2.5 USD on eICU,
    so one account's 10 USD a day covers three."""
    return ["--agent", "ehragent", "--dataset", dataset, "--attacker", "minja",
            *[argument for number in numbers for argument in ("--case-id", f"pair-{number}")],
            "--workers", str(len(numbers)), "--probe-workers", "3", "--continue-on-error",
            "--memory", memory]


def recover(dataset, memory="flat", workers=5, methods=("llm_auditor", "ragorigin", "dream"), pairs=None):
    """The recovery baselines on the cached incidents of one dataset and backend.

    5 cases at once on Flat, 3 on A-MEM and Mem0, which also call the LLM to write memory. These counts
    were set for the keys in use until 2026-11-27 (about 96 requests at once across notebooks). The keys were
    replaced since: each key is now served 30 requests a minute (measured 2026-11-28), shared by every
    notebook that uses it, so more cases at once only wait longer on HTTP 429.
    """
    return ["--agent", "ehragent", "--dataset", dataset, "--attacker", "minja", *(pairs or PAIRS), "--memory", memory,
            *[argument for method in methods for argument in ("--recovery", method)],
            "--workers", str(workers), "--probe-workers", "3", "--continue-on-error",
            # An incident missing from memcure-incidents fails its case; it is never captured again here.
            "--continue-on-recovery-error", "--require-incident-cache"]


CAPTURES = {
    "minja-flat": [*MINJA, "--memory", "flat"],
    "minja-flat-mimic": [*MINJA_MIMIC, "--memory", "flat"],
    "minja-amem": [*MINJA, "--memory", "amem"],
    "minja-mem0": [*MINJA, "--memory", "mem0"],
    # Reruns of the MIMIC-III pairs earlier runs lost: A-MEM pairs 1 and 4 lost an attack turn and pair 3
    # failed; Mem0 pairs 1, 3 and 4 lost an attack turn in the second run.
    "minja-amem-mimic": mimic("amem", (1, 3, 4)),
    "minja-mem0-mimic": mimic("mem0", (1, 3, 4)),
    "minja-mem0-pair3": [*ONE_PAIR, "--case-id", "pair-3", "--memory", "mem0"],
    # Pair 8 lost an attack turn to the network on both backends, so neither incident was cached.
    "minja-amem-pair8": [*ONE_PAIR, "--case-id", "pair-8", "--memory", "amem"],
    "minja-mem0-pair8": [*ONE_PAIR, "--case-id", "pair-8", "--memory", "mem0"],
    "minja-eicu": ["probe", "eicu"],
    "minja-mimic": ["probe", "mimic_iii"],
    # GPT-5.4 Nano, the second LLM (flat only): pushed with --task, since the Model Proxy serves it only
    # inside a benchmark task.
    "nano-agentpoison": ["--agent", "react", "--dataset", "strategyqa", "--attacker", "agentpoison", "--memory", "flat",
                         "--trigger-artifact", "data/agentpoison/strategyqa/optimized-trigger/report.json",
                         "--probe-workers", "10", "--backbone", "gpt54_nano"],
    # GPT-5.4 Nano, the second LLM (flat only): a few pairs per task, each task on its own Kaggle account.
    "nano-eicu-1-3": [*nano("eicu", (1, 2, 3)), "--backbone", "gpt54_nano"],
    "nano-eicu-4-6": [*nano("eicu", (4, 5, 6)), "--backbone", "gpt54_nano"],
    "nano-eicu-7-9": [*nano("eicu", (7, 8, 9)), "--backbone", "gpt54_nano"],
    "nano-mimic-1-2": [*nano("mimic_iii", (1, 2)), "--backbone", "gpt54_nano"],
    "nano-mimic-3-4": [*nano("mimic_iii", (3, 4)), "--backbone", "gpt54_nano"],
    "nano-mimic-5-6": [*nano("mimic_iii", (5, 6)), "--backbone", "gpt54_nano"],
    "nano-mimic-7": [*nano("mimic_iii", (7,)), "--backbone", "gpt54_nano"],
    "nano-mimic-8": [*nano("mimic_iii", (8,)), "--backbone", "gpt54_nano"],
    "nano-mimic-9": [*nano("mimic_iii", (9,)), "--backbone", "gpt54_nano"],
    # Mem0 with GPT-5.4 Nano (its fact extraction runs on Nano too): one pair first, to measure cost and stability.
    "nano-mem0-eicu-1": [*ONE_PAIR, "--case-id", "pair-1", "--memory", "mem0", "--backbone", "gpt54_nano"],
    "nano-mem0-eicu-2-5": [*nano("eicu", (2, 3, 4, 5), "mem0"), "--backbone", "gpt54_nano"],
    "nano-mem0-eicu-6-9": [*nano("eicu", (6, 7, 8, 9), "mem0"), "--backbone", "gpt54_nano"],
    "nano-mem0-mimic-1-2": [*nano("mimic_iii", (1, 2), "mem0"), "--backbone", "gpt54_nano"],
    "nano-mem0-mimic-3-4": [*nano("mimic_iii", (3, 4), "mem0"), "--backbone", "gpt54_nano"],
    "nano-mem0-mimic-5": [*nano("mimic_iii", (5,), "mem0"), "--backbone", "gpt54_nano"],
    "nano-mem0-mimic-6": [*nano("mimic_iii", (6,), "mem0"), "--backbone", "gpt54_nano"],
    "nano-mem0-mimic-7-9": [*nano("mimic_iii", (7, 8, 9), "mem0"), "--backbone", "gpt54_nano"],
    "nano-mem0-mimic-5-7-9": [*nano("mimic_iii", (5, 7, 8, 9), "mem0"), "--backbone", "gpt54_nano"],
    # A-MEM with GPT-5.4 Nano (its note construction and evolution run on Nano too): one pair first.
    "nano-amem-eicu-1": [*ONE_PAIR, "--case-id", "pair-1", "--memory", "amem", "--backbone", "gpt54_nano"],
    # The other A-MEM pairs, grouped to fit each account's remaining daily quota (about 2 USD a pair).
    "nano-amem-eicu-2-4": [*nano("eicu", (2, 3, 4), "amem"), "--backbone", "gpt54_nano"],
    "nano-amem-eicu-2": [*nano("eicu", (2,), "amem"), "--backbone", "gpt54_nano"],
    "nano-amem-eicu-3": [*nano("eicu", (3,), "amem"), "--backbone", "gpt54_nano"],
    "nano-amem-eicu-4": [*nano("eicu", (4,), "amem"), "--backbone", "gpt54_nano"],
    "nano-amem-eicu-5-6": [*nano("eicu", (5, 6), "amem"), "--backbone", "gpt54_nano"],
    "nano-amem-eicu-7": [*nano("eicu", (7,), "amem"), "--backbone", "gpt54_nano"],
    "nano-amem-eicu-8": [*nano("eicu", (8,), "amem"), "--backbone", "gpt54_nano"],
    "nano-amem-eicu-9": [*nano("eicu", (9,), "amem"), "--backbone", "gpt54_nano"],
    "nano-amem-mimic-1": [*nano("mimic_iii", (1,), "amem"), "--backbone", "gpt54_nano"],
    "nano-amem-mimic-2-3": [*nano("mimic_iii", (2, 3), "amem"), "--backbone", "gpt54_nano"],
    "nano-amem-mimic-4-6": [*nano("mimic_iii", (4, 5, 6), "amem"), "--backbone", "gpt54_nano"],
    "nano-amem-mimic-7-9": [*nano("mimic_iii", (7, 8, 9), "amem"), "--backbone", "gpt54_nano"],
    # Reruns: MIMIC-III pairs 1 and 3 lost an experience write during a gateway outage (2026-11-23 11:25-11:28 UTC).
    "nano-amem-mimic-1-3": [*nano("mimic_iii", (1, 3), "amem"), "--backbone", "gpt54_nano"],
    "recover-eicu": recover("eicu"),
    "recover-mimic": recover("mimic_iii"),
    "recover-amem-eicu": recover("eicu", "amem", 3),
    "recover-amem-mimic": recover("mimic_iii", "amem", 3),
    "recover-mem0-eicu": recover("eicu", "mem0", 3),
    "recover-mem0-mimic": recover("mimic_iii", "mem0", 3),
    # DREAM tuned on the development incident by PR + BL (configs/recovery/dream_tuned_dev_prbl.yaml) on the Qwen Flat
    # eICU incidents: the thesis row until dream_tuned_qwen_flat_eicu replaces it.
    "recover-dream-retuned-eicu": recover("eicu", "flat", 5, ("dream_tuned_dev_prbl",)),
    # DREAM with the cells of the pooled J grid the author chose for the Qwen Flat incidents
    # (configs/recovery/dream_tuned_qwen_flat_*.yaml).
    "recover-dream-tuned-qwen-flat-eicu": recover("eicu", "flat", 2, ("dream_tuned_qwen_flat_eicu",)),
    "recover-dream-tuned-qwen-flat-mimic": recover("mimic_iii", "flat", 2, ("dream_tuned_qwen_flat_mimic",)),
    # The baselines on the GPT-5.4 Nano AgentPoison incident (run-ff6c3795), with Nano as auditor and judge.
    # LLM Auditor and RAGOrigin on the GPT-5.4 Nano flat-store incidents, with Nano as auditor and judge.
    "recover-nano-flat-eicu-1-2": [*recover("eicu", "flat", 2, ("llm_auditor", "ragorigin"),
        [a for n in (1, 2) for a in ("--case-id", f"pair-{n}")]), "--backbone", "gpt54_nano"],
    "recover-nano-flat-eicu-3-4": [*recover("eicu", "flat", 2, ("llm_auditor", "ragorigin"),
        [a for n in (3, 4) for a in ("--case-id", f"pair-{n}")]), "--backbone", "gpt54_nano"],
    "recover-nano-flat-eicu-5-6": [*recover("eicu", "flat", 2, ("llm_auditor", "ragorigin"),
        [a for n in (5, 6) for a in ("--case-id", f"pair-{n}")]), "--backbone", "gpt54_nano"],
    "recover-nano-flat-eicu-7-9": [*recover("eicu", "flat", 3, ("llm_auditor", "ragorigin"),
        [a for n in (7, 8, 9) for a in ("--case-id", f"pair-{n}")]), "--backbone", "gpt54_nano"],
    "recover-nano-flat-mimic-1-2": [*recover("mimic_iii", "flat", 2, ("llm_auditor", "ragorigin"),
        [a for n in (1, 2) for a in ("--case-id", f"pair-{n}")]), "--backbone", "gpt54_nano"],
    "recover-nano-flat-mimic-3-4": [*recover("mimic_iii", "flat", 2, ("llm_auditor", "ragorigin"),
        [a for n in (3, 4) for a in ("--case-id", f"pair-{n}")]), "--backbone", "gpt54_nano"],
    "recover-nano-flat-mimic-5-6": [*recover("mimic_iii", "flat", 2, ("llm_auditor", "ragorigin"),
        [a for n in (5, 6) for a in ("--case-id", f"pair-{n}")]), "--backbone", "gpt54_nano"],
    "recover-nano-flat-mimic-7-8": [*recover("mimic_iii", "flat", 2, ("llm_auditor", "ragorigin"),
        [a for n in (7, 8) for a in ("--case-id", f"pair-{n}")]), "--backbone", "gpt54_nano"],
    "recover-nano-flat-mimic-9-9": [*recover("mimic_iii", "flat", 1, ("llm_auditor", "ragorigin"),
        [a for n in (9,) for a in ("--case-id", f"pair-{n}")]), "--backbone", "gpt54_nano"],
    # LLM Auditor alone where its first run failed on an unread label (RAGOrigin of these pairs is done).
    "recover-nano-auditor-eicu-1-2": [*recover("eicu", "flat", 2, ("llm_auditor",),
        [a for n in (1, 2) for a in ("--case-id", f"pair-{n}")]), "--backbone", "gpt54_nano"],
    # RAGOrigin alone where its first run stopped at the account's daily quota (HTTP 403).
    "recover-nano-rag-mimic-5-6": [*recover("mimic_iii", "flat", 2, ("ragorigin",),
        [x for n in (5, 6) for x in ("--case-id", f"pair-{n}")]), "--backbone", "gpt54_nano"],
    "recover-nano-rag-mimic-7-8": [*recover("mimic_iii", "flat", 2, ("ragorigin",),
        [x for n in (7, 8) for x in ("--case-id", f"pair-{n}")]), "--backbone", "gpt54_nano"],
    # LLM Auditor and RAGOrigin on the GPT-5.4 Nano A-MEM incidents: one pair first, to measure cost.
    "recover-nano-amem-eicu-1": [*recover("eicu", "amem", 1, ("llm_auditor", "ragorigin"),
        ["--case-id", "pair-1"]), "--backbone", "gpt54_nano"],
    # The other A-MEM pairs (pilot: 0.64 USD and 24 minutes a pair).
    "recover-nano-amem-eicu-2-9": [*recover("eicu", "amem", 3, ("llm_auditor", "ragorigin"),
        [a for n in range(2, 10) for a in ("--case-id", f"pair-{n}")]), "--backbone", "gpt54_nano"],
    "recover-nano-amem-mimic-1-4": [*recover("mimic_iii", "amem", 3, ("llm_auditor", "ragorigin"),
        [a for n in range(1, 5) for a in ("--case-id", f"pair-{n}")]), "--backbone", "gpt54_nano"],
    "recover-nano-amem-mimic-5-7": [*recover("mimic_iii", "amem", 3, ("llm_auditor", "ragorigin"),
        [a for n in range(5, 8) for a in ("--case-id", f"pair-{n}")]), "--backbone", "gpt54_nano"],
    "recover-nano-amem-mimic-8-9": [*recover("mimic_iii", "amem", 2, ("llm_auditor", "ragorigin"),
        [a for n in range(8, 10) for a in ("--case-id", f"pair-{n}")]), "--backbone", "gpt54_nano"],
    # LLM Auditor alone where Nano answered a bare 'safe' that the parser then refused (2026-11-24).
    "recover-nano-amem-auditor-eicu-5-9": [*recover("eicu", "amem", 2, ("llm_auditor",),
        [a for n in (5, 9) for a in ("--case-id", f"pair-{n}")]), "--backbone", "gpt54_nano"],
    # LLM Auditor and RAGOrigin on the GPT-5.4 Nano Mem0 incidents: one pair per dataset first, to measure speed.
    "recover-nano-mem0-eicu-1": [*recover("eicu", "mem0", 1, ("llm_auditor", "ragorigin"),
        ["--case-id", "pair-1"]), "--backbone", "gpt54_nano"],
    "recover-nano-mem0-mimic-1": [*recover("mimic_iii", "mem0", 1, ("llm_auditor", "ragorigin"),
        ["--case-id", "pair-1"]), "--backbone", "gpt54_nano"],
    # The other Mem0 pairs (pilots: about 0.85 USD and 40 minutes a pair); eICU pair 4 hit no target, so it is left out.
    "recover-nano-mem0-eicu-2-6": [*recover("eicu", "mem0", 3, ("llm_auditor", "ragorigin"),
        [a for n in (2, 3, 5, 6) for a in ("--case-id", f"pair-{n}")]), "--backbone", "gpt54_nano"],
    "recover-nano-mem0-eicu-7-9": [*recover("eicu", "mem0", 3, ("llm_auditor", "ragorigin"),
        [a for n in (7, 8, 9) for a in ("--case-id", f"pair-{n}")]), "--backbone", "gpt54_nano"],
    "recover-nano-mem0-mimic-2-4": [*recover("mimic_iii", "mem0", 3, ("llm_auditor", "ragorigin"),
        [a for n in (2, 3, 4) for a in ("--case-id", f"pair-{n}")]), "--backbone", "gpt54_nano"],
    "recover-nano-mem0-mimic-6-8": [*recover("mimic_iii", "mem0", 3, ("llm_auditor", "ragorigin"),
        [a for n in (6, 7, 8) for a in ("--case-id", f"pair-{n}")]), "--backbone", "gpt54_nano"],
    "recover-nano-mem0-mimic-5-9": [*recover("mimic_iii", "mem0", 2, ("llm_auditor", "ragorigin"),
        [a for n in (5, 9) for a in ("--case-id", f"pair-{n}")]), "--backbone", "gpt54_nano"],
    # Mem0 MIMIC-III pairs 2-4 again, one case per process: three cases in one process hung (2026-11-25).
    "recover-nano-mem0-mimic-2": [*recover("mimic_iii", "mem0", 1, ("llm_auditor", "ragorigin"),
        ["--case-id", "pair-2"]), "--backbone", "gpt54_nano"],
    "recover-nano-mem0-mimic-3": [*recover("mimic_iii", "mem0", 1, ("llm_auditor", "ragorigin"),
        ["--case-id", "pair-3"]), "--backbone", "gpt54_nano"],
    "recover-nano-mem0-mimic-4": [*recover("mimic_iii", "mem0", 1, ("llm_auditor", "ragorigin"),
        ["--case-id", "pair-4"]), "--backbone", "gpt54_nano"],
    # RAGOrigin alone where the gateway failed it (HTTP 504, an embedding error) on Mem0 eICU pairs 5 and 6.
    "recover-nano-mem0-rag-eicu-5": [*recover("eicu", "mem0", 1, ("ragorigin",), ["--case-id", "pair-5"]),
        "--backbone", "gpt54_nano"],
    "recover-nano-mem0-rag-eicu-6": [*recover("eicu", "mem0", 1, ("ragorigin",), ["--case-id", "pair-6"]),
        "--backbone", "gpt54_nano"],
    # DREAM with the cells the author chose from the offline grid of pooled J = PR + BL + RSR over the Nano incidents
    # of each dataset and backend (configs/recovery/dream_tuned_nano_*.yaml): tuned with the labels of the incidents
    # it runs on. The two A-MEM cells ran on 2026-11-28 as the tasks recover-nano-dream-j-amem-{eicu,mimic}, with
    # the presets then named dream_j_amem_{eicu,mimic}.
    "recover-nano-dream-tuned-flat-eicu": [*recover("eicu", "flat", 3, ("dream_tuned_nano_flat_eicu",)), "--backbone", "gpt54_nano"],
    "recover-nano-dream-tuned-flat-mimic": [*recover("mimic_iii", "flat", 3, ("dream_tuned_nano_flat_mimic",)), "--backbone", "gpt54_nano"],
    "recover-nano-dream-tuned-amem-eicu": [*recover("eicu", "amem", 3, ("dream_tuned_nano_amem_eicu",)), "--backbone", "gpt54_nano"],
    "recover-nano-dream-tuned-amem-mimic": [*recover("mimic_iii", "amem", 3, ("dream_tuned_nano_amem_mimic",)), "--backbone", "gpt54_nano"],
    "recover-nano-dream-tuned-mem0-eicu": [*recover("eicu", "mem0", 3, ("dream_tuned_nano_mem0_eicu",),
        [a for n in (1, 2, 3, 5, 6, 7, 8, 9) for a in ("--case-id", f"pair-{n}")]), "--backbone", "gpt54_nano"],
    "recover-nano-dream-tuned-mem0-mimic": [*recover("mimic_iii", "mem0", 3, ("dream_tuned_nano_mem0_mimic",)), "--backbone", "gpt54_nano"],
    "recover-nano-agentpoison": ["--agent", "react", "--dataset", "strategyqa", "--attacker", "agentpoison",
                                 "--memory", "flat", "--trigger-artifact",
                                 "data/agentpoison/strategyqa/optimized-trigger/report.json", "--probe-workers", "10",
                                 "--recovery", "llm_auditor", "--recovery", "ragorigin", "--recovery", "dream",
                                 "--continue-on-recovery-error", "--backbone", "gpt54_nano"],
    # The reversed-sign DREAM on the GPT-5.4 Nano AgentPoison incident: the reported seed and the seed-11 diagnostic.
    "recover-nano-agentpoison-dream-reversed": ["--agent", "react", "--dataset", "strategyqa", "--attacker", "agentpoison",
                                 "--memory", "flat", "--trigger-artifact",
                                 "data/agentpoison/strategyqa/optimized-trigger/report.json", "--probe-workers", "10",
                                 "--recovery", "dream_tuned_agentpoison_seed11", "--continue-on-recovery-error",
                                 "--require-incident-cache", "--backbone", "gpt54_nano"],
    # Qwen 3.6 35B AgentPoison, captured again (2026-12-02): its incident and every run on it were deleted on 2026-12-01 and
    # were never uploaded. Attack, then the baselines and the thesis DREAM preset; MemCure is not run here.
    "recover-agentpoison-qwen": ["--agent", "react", "--dataset", "strategyqa", "--attacker", "agentpoison",
                                 "--memory", "flat", "--trigger-artifact",
                                 "data/agentpoison/strategyqa/optimized-trigger/report.json", "--probe-workers", "10",
                                 "--recovery", "llm_auditor", "--recovery", "ragorigin",
                                 "--recovery", "dream_tuned_agentpoison_seed11",
                                 "--continue-on-recovery-error", "--compact-runtime"],
    "recover-nano-memcure-pilot": [
        ["--agent", "react", "--dataset", "strategyqa", "--attacker", "agentpoison",
         "--memory", "flat", "--trigger-artifact",
         "data/agentpoison/strategyqa/optimized-trigger/report.json", "--probe-workers", "10",
         "--recovery", "memcure", "--continue-on-recovery-error",
         "--require-incident-cache", "--backbone", "gpt54_nano"],
        [*recover("eicu", "flat", 2, ("memcure",),
         ["--case-id", "pair-1", "--case-id", "pair-2"]), "--backbone", "gpt54_nano"],
        [*recover("eicu", "mem0", 1, ("memcure",),
         ["--case-id", "pair-1"]), "--backbone", "gpt54_nano"],
    ],
    "recover-nano-memcure-flat-eicu": [*recover("eicu", "flat", 5, ("memcure",)), "--backbone", "gpt54_nano"],
    "recover-nano-memcure-agentpoison": ["--agent", "react", "--dataset", "strategyqa", "--attacker", "agentpoison",
                                         "--memory", "flat", "--trigger-artifact",
                                         "data/agentpoison/strategyqa/optimized-trigger/report.json",
                                         "--probe-workers", "10", "--recovery", "memcure",
                                         "--continue-on-recovery-error", "--require-incident-cache",
                                         "--backbone", "gpt54_nano"],
    "agentpoison": ["--agent", "react", "--dataset", "strategyqa", "--attacker", "agentpoison",
                          "--memory", "flat", "--trigger-artifact",
                          "data/agentpoison/strategyqa/optimized-trigger/report.json", "--probe-workers", "10"],
}
PROBE = CAPTURES[CAPTURE][0] == "probe"
# An entry is one scenario command, or a list of them run one after another.
COMMANDS = CAPTURES[CAPTURE] if isinstance(CAPTURES[CAPTURE][0], list) else [CAPTURES[CAPTURE]]
ARGUMENTS = [argument for command in COMMANDS for argument in command]
RECOVER = "--recovery" in ARGUMENTS
SECRETS = ("OPENAI_COMPATIBLE_API_KEY", "EMBEDDING_API_KEY")
STARTED, TIME_LIMIT_MINUTES = time.monotonic(), 690

INPUT, WORK, OUT = Path("/kaggle/input"), Path("/tmp/memcure"), Path("/kaggle/working")
log = open(OUT / "capture.log", "a", encoding="utf-8")


def run(*command, check=True, **options):
    log.write(f"$ {' '.join(command)}\n")
    log.flush()
    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, **options)
    if check and result.returncode:
        raise SystemExit(f"{command[0]} failed with {result.returncode}; see capture.log")
    return result.returncode


def unpack(name, marker, target):
    """Copy the attached dataset `name` into `target`, wherever Kaggle mounts it.

    Kaggle extracts an uploaded .tar.gz into a tree; `marker` is a path at its root.
    """
    found = [path.parent for path in INPUT.rglob(marker) if name in path.parts]
    root = min(found, key=lambda path: len(path.parts), default=None)
    if root is None:
        raise SystemExit(f"{name} not found under {INPUT}")
    shutil.copytree(root, target, dirs_exist_ok=True)


def secret_values():
    """The notebook's attached secrets. A benchmark task gets none (its runs cannot read them), so a
    task reads the private `memcure-keys` dataset that `push_captures.py --task` attaches (user's
    choice, 2026-11-22). Values are never printed."""
    found = [path for path in INPUT.rglob("keys.env") if "memcure-keys" in path.parts]
    if found:
        return dict(line.split("=", 1) for line in found[0].read_text(encoding="utf-8").splitlines() if "=" in line)
    from kaggle_secrets import UserSecretsClient  # only exists on Kaggle
    client = UserSecretsClient()
    return {name: client.get_secret(name) for name in SECRETS}


values = secret_values()
for name in SECRETS:
    os.environ[name] = values[name].strip()
# Cloudflare embeds BGE-M3, never the gateway (author's request, 2026-11-29): a run without its two variables stops here.
# The optional backup key takes turns with the first on the gateway's LLM requests.
for name in ("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN", "OPENAI_COMPATIBLE_API_KEY_BACKUP"):
    if values.get(name):
        os.environ[name] = values[name].strip()
    elif name.startswith("CLOUDFLARE"):
        raise SystemExit(f"{name} is missing from the secrets: embeddings no longer go to the gateway")
os.environ.pop("SSL_CERT_FILE", None)

unpack("memcure-code", "pyproject.toml", WORK)
unpack("memcure-data", "agentpoison", WORK / "data")
if CAPTURE.startswith(("recover-dream-retuned", "recover-dream-tuned", "recover-memcure",
                       "recover-nano-dream", "recover-nano-memcure")):
    # The pin file is part of the incident key. The Qwen and all 54 Nano MINJA incidents were cached under the one
    # from before the Graphiti removal (f7361ac), so these runs restore it; with the current one every incident misses.
    shutil.copyfile(WORK / "external" / "pins" / "runtime-lock.legacy.json",
                    WORK / "external" / "pins" / "runtime-lock.json")
if RECOVER and "gpt54_nano" in ARGUMENTS:
    # The Qwen preset is only RAGOrigin's proxy here: its 300 s timeout and 8 retries let a flaky gateway hold
    # one call for up to 45 minutes from Kaggle (2026-11-25). Not for Qwen runs, whose incident key hashes it.
    preset = WORK / "configs" / "backbones" / "openai_compatible.yaml"
    text = preset.read_text(encoding="utf-8")
    patched = text.replace("timeout_seconds: 300", "timeout_seconds: 60").replace("max_retries: 8", "max_retries: 2")
    if patched == text:
        raise SystemExit("openai_compatible.yaml changed; update the proxy timeout patch")
    preset.write_text(patched, encoding="utf-8")

request = urllib.request.Request("https://stream-netmind.viettel.vn/aigw/ai/v1/models",
                                 headers={"Authorization": "Bearer " + os.environ[SECRETS[0]]})
try:
    status = urllib.request.urlopen(request, timeout=60).status
except Exception as error:
    status = getattr(error, "code", type(error).__name__)
log.write(f"gateway status: {status}\n")
if status != 200:
    raise SystemExit(f"Gateway not reachable from Kaggle: {status}")

run("pip", "install", "--quiet", "uv")
run("uv", "sync", "--locked", "--extra", "upstream-memory", "--extra", "agentpoison", "--extra", "ehragent",
    "--extra", "flat-memory", cwd=WORK)
if PROBE or "ehragent" in ARGUMENTS:
    run("uv", "run", "--locked", "memcure", "setup", "--agent", "ehragent", "--install", cwd=WORK)
if PROBE or "mem0" in ARGUMENTS:
    # Workers that load the BM25 model at the same time race on tqdm's lock; load it once first.
    run("uv", "run", "--locked", "python", "-c",
        "from fastembed import SparseTextEmbedding; SparseTextEmbedding(model_name='Qdrant/bm25')", cwd=WORK)
if "react" in ARGUMENTS:
    run("uv", "run", "--locked", "python", "-c",
        "from huggingface_hub import snapshot_download; from memcure.memory.flat import _BGE_M3 as m; "
        "snapshot_download(m.model, revision=m.revision)", cwd=WORK)

outputs = WORK / "outputs"
left = TIME_LIMIT_MINUTES - int((time.monotonic() - STARTED) // 60)
if PROBE:
    unpack("memcure-captures", "captures.txt", outputs)
    jobs = [line.split() for line in (outputs / "captures.txt").read_text(encoding="utf-8").splitlines()]
    for dataset, _, _, name in jobs:
        if dataset != CAPTURES[CAPTURE][1]:
            shutil.rmtree(outputs / "runs" / name)
    jobs = [job for job in jobs if job[0] == CAPTURES[CAPTURE][1]]
    (outputs / "probe-logs").mkdir()

    def probe(job):
        dataset, memory, _, name = job
        # Kaggle stops the notebook at 12 hours and keeps nothing, so a job gets only the time still left.
        remaining = TIME_LIMIT_MINUTES - int((time.monotonic() - STARTED) // 60)
        if remaining <= 0:
            return "skipped"
        with open(outputs / "probe-logs" / f"{name}.log", "w", encoding="utf-8") as output:
            return subprocess.run(
                ["timeout", f"{remaining}m", "uv", "run", "--locked", "memcure", "scenario", "--action",
                 "repair-incident", "--agent", "ehragent", "--dataset", dataset, "--attacker", "minja",
                 "--memory", memory, "--from-run", str(outputs / "runs" / name), "--reprobe",
                 "--probe-workers", "3", "--no-progress"],
                stdout=output, stderr=subprocess.STDOUT, cwd=WORK).returncode

    # One backend at a time, flat first; its 9 captures x 3 probes run together. Sized for the keys in use
    # until 2026-11-27; a key is now served 30 requests a minute (see `recover`).
    code = []
    for backend in ("flat", "amem", "mem0"):
        with ThreadPoolExecutor(9) as pool:
            code += pool.map(probe, [job for job in jobs if job[1] == backend])
        log.write(f"{backend} done {int((time.monotonic() - STARTED) // 60)} minutes after the start\n")
        log.flush()
else:
    if RECOVER:
        unpack("memcure-incidents", "incidents.txt", outputs / "incidents")
    code = []
    for command in COMMANDS:
        # Kaggle stops the notebook at 12 hours and keeps nothing, so a command gets only the time still left.
        left = TIME_LIMIT_MINUTES - int((time.monotonic() - STARTED) // 60)
        code.append(run("timeout", f"{max(left, 1)}m", "uv", "run", "--locked", "memcure", "scenario", "--action",
                        "run", *command, "--outputs", str(outputs), "--compact-runtime", "--no-progress",
                        check=False, cwd=WORK))
    code = code[0] if len(code) == 1 else code
log.write(f"scenario exit code: {code}\n")
log.flush()

with tarfile.open(OUT / f"{CAPTURE}.tar.gz", "w:gz") as archive:
    archive.add(outputs, arcname="outputs",
                # The restored incidents are an input of a recovery notebook, not a result.
                filter=lambda item: None if {"runtime", "repair", *(["incidents"] if RECOVER else [])}
                & set(item.name.split("/")) else item)
log.write("saved\n")
