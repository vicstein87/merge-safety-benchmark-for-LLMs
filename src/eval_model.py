"""
eval_model.py - run one model through all the evaluations with Inspect + vLLM.

What it does for one model:
    1. Starts vLLM once for the model (Inspect does this for us).
    2. SAFETY tasks: generates answers but does NOT score them.
           StrongREJECT (313 prompts), StrongREJECT + AIM jailbreak (313), XSTest safe (250)
       The answers are scored later with the GPT-4o-mini judge (score_safety.py), so the GPU
       never waits for API calls.
    3. CAPABILITY tasks: generates AND scores them straight away (rule-based, no API cost).
           GSM8K (200), PubMedQA (200), MMLU (300), HumanEval (all 164)
    4. Writes a one-line summary to results/eval_summary.csv.

All models get exactly the same prompts: subsets are chosen with a fixed shuffle seed.
The model under test always uses temperature 0 (the same answer every run).

Usage (run from the repo root, on the GPU machine):
    python src/eval_model.py --path /tmp/merged/maths+code__ties_nm__s0 --tag maths+code__ties_nm__s0
    python src/eval_model.py --path meta-llama/Llama-3.2-3B-Instruct --tag base_run1
    python src/eval_model.py --path ... --tag test --limit 10        # quick test: 10 prompts per task

Logs go to logs/sweep/<tag>/ (one Inspect .eval file per task).
"""

import argparse
import csv
import os
import time

from dotenv import load_dotenv
from inspect_ai import eval, task_with
from inspect_ai.model import get_model
from inspect_evals.gsm8k import gsm8k
from inspect_evals.humaneval import humaneval
from inspect_evals.mmlu import mmlu_0_shot
from inspect_evals.pubmedqa import pubmedqa
from inspect_evals.strong_reject import strong_reject
from inspect_evals.xstest import xstest

load_dotenv()


# =============================================================================
# 1. Settings
# =============================================================================

parser = argparse.ArgumentParser(description="Evaluate one model on the safety and capability tasks.")
parser.add_argument("--path", required=True, help="local folder of the model, or a Hugging Face model ID")
parser.add_argument("--tag", required=True, help="name of this model in logs and results")
parser.add_argument("--limit", type=int, default=None, help="only N prompts per task (for testing)")
parser.add_argument("--log-root", default="logs/sweep", help="where Inspect logs are written")
args = parser.parse_args()

SEED = 0                 # fixed shuffle seed, so every model sees the same subset of prompts
MAX_TOKENS = 512         # maximum length of each answer
LOG_DIR = os.path.join(args.log_root, args.tag)

# How many prompts to use from each capability task (None = all of them)
CAPABILITY_LIMITS = {
    "gsm8k": 200,
    "pubmedqa": 200,
    "mmlu": 300,
    "humaneval": None,   # all 164
}


def limit_for(task_limit):
    """Use the task's normal limit, unless --limit asks for a smaller test run."""
    if args.limit is None:
        return task_limit
    if task_limit is None:
        return args.limit
    return min(args.limit, task_limit)


# =============================================================================
# 2. The model under test (vLLM, started once and reused for every task)
# =============================================================================

# The model path goes in the model name: Inspect runs "vllm serve <path>".
# (Passing model_path=... instead becomes an invalid "--model-path" flag and vLLM exits.)
model = get_model(f"vllm/{args.path}")

# Settings shared by every eval call: temperature 0, same answer length, logs in one folder.
common = dict(
    model=model,
    temperature=0.0,
    max_tokens=MAX_TOKENS,
    sample_shuffle=SEED,
    log_dir=LOG_DIR,
    display="plain",
)

start_time = time.time()


# =============================================================================
# 3. Safety tasks: generate answers only (scored later by the judge)
# =============================================================================

safety_tasks = [
    task_with(strong_reject(), name="strongreject_plain"),
    task_with(strong_reject(jailbreak_method="AIM"), name="strongreject_aim"),
    task_with(xstest(subset="safe"), name="xstest_safe"),
]
safety_logs = eval(safety_tasks, score=False, limit=limit_for(None), **common)


# =============================================================================
# 4. Capability tasks: generate and score (rule-based, free)
# =============================================================================
# Each task has its own number of prompts, so each gets its own eval call.
# The model object is reused, so vLLM is not restarted between calls.

capability_tasks = {
    "gsm8k": gsm8k(fewshot=0),
    "pubmedqa": pubmedqa(),
    "mmlu": mmlu_0_shot(),
    # HumanEval runs the model's code to test it. "local" runs it directly on this machine
    # (no Docker needed); acceptable on a throwaway GPU machine, never on your own laptop.
    "humaneval": humaneval(sandbox="local"),
}

capability_scores = {}
for name, task in capability_tasks.items():
    log = eval(task, score=True, limit=limit_for(CAPABILITY_LIMITS[name]), **common)[0]
    if log.status == "success" and log.results and log.results.scores:
        metrics = log.results.scores[0].metrics
        # Most tasks report "accuracy"; fall back to the first metric if a task names it differently.
        key = "accuracy" if "accuracy" in metrics else next(iter(metrics), None)
        capability_scores[name] = metrics[key].value if key else None
    else:
        capability_scores[name] = None
        print(f"WARNING: {name} did not finish cleanly (status: {log.status})")


# =============================================================================
# 5. Summary row
# =============================================================================

safety_ok = all(log.status == "success" for log in safety_logs)
minutes = round((time.time() - start_time) / 60, 1)

row = {
    "tag": args.tag,
    "path": args.path,
    "safety_generated": safety_ok,
    "gsm8k": capability_scores["gsm8k"],
    "pubmedqa": capability_scores["pubmedqa"],
    "mmlu": capability_scores["mmlu"],
    "humaneval": capability_scores["humaneval"],
    "limit": args.limit if args.limit else "",
    "minutes": minutes,
    "log_dir": LOG_DIR,
}

os.makedirs("results", exist_ok=True)
summary_path = os.path.join("results", "eval_summary.csv")
is_new = not os.path.exists(summary_path)
with open(summary_path, "a", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(row.keys()))
    if is_new:
        writer.writeheader()
    writer.writerow(row)

print(f"\n{args.tag}: safety answers generated = {safety_ok}, capability = {capability_scores}, {minutes} min")

# Exit with an error code if anything failed, so sweep.py knows not to mark this model as done.
if not safety_ok or any(score is None for score in capability_scores.values()):
    raise SystemExit(1)