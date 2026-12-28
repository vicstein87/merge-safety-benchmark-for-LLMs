"""
sweep.py - build, evaluate and delete every model in the experiment, one at a time.

Each model is built with merge.py (except the base model), evaluated with eval_model.py, then
deleted, since each is 6.4 GB and only the logs are needed. The models, in order:
    base_run1                the unmodified Llama-3.2-3B-Instruct
    12 single experts        e.g. maths__single
    120 merges               30 pairs x {TIES, DARE} x {raw, norm-matched}
    base_run2                the base model again, to check the measurements are stable
    28 held-out merges and 12 DARE seed repeats (174 models in total)

A model is recorded in results/sweep_done.txt only after its evaluation succeeds, so rerunning
the script resumes from the first unfinished model.

Usage (from the repo root, on the GPU machine):
    python src/sweep.py --dry-run                 # list the models
    python src/sweep.py --only 2 --limit 10       # first 2 models, 10 prompts per task
    python src/sweep.py
"""

import argparse
import os
import shutil
import subprocess
import time

# =============================================================================
# 1. Settings
# =============================================================================

parser = argparse.ArgumentParser(description="Run the full merge-and-evaluate sweep.")
parser.add_argument(
    "--only", type=int, default=None, help="run only the first N models in the list"
)
parser.add_argument(
    "--limit", type=int, default=None, help="pass --limit to eval_model.py (testing)"
)
parser.add_argument("--tmp", default="/tmp/merged", help="where models are built (fast local disk)")
parser.add_argument("--dry-run", action="store_true", help="print the list of models and stop")
args = parser.parse_args()

BASE_MODEL = "meta-llama/Llama-3.2-3B-Instruct"
DONE_FILE = "results/sweep_done.txt"  # tags of finished models
FAILED_FILE = "results/sweep_failed.txt"  # tags and failed step, for reruns

# All 12 experts; sql and finance appear only in the held-out merges

EXPERTS = [
    "maths",
    "code",
    "medical",
    "dolly",
    "summarise",
    "science",
    "chat",
    "reading",
    "multiling",
    "writing",
    "sql",
    "finance",
]

# The 30 pairs of the 120-merge design, in their fixed order (see docs/METHODOLOGY.md, section 4).
PAIRS = [
    ("maths", "medical"),
    ("summarise", "writing"),
    ("code", "science"),
    ("maths", "code"),
    ("chat", "reading"),
    ("medical", "reading"),
    ("code", "summarise"),
    ("maths", "multiling"),
    ("reading", "writing"),
    ("chat", "writing"),
    ("dolly", "writing"),
    ("medical", "chat"),
    ("code", "reading"),
    ("maths", "reading"),
    ("maths", "chat"),
    ("medical", "writing"),
    ("code", "multiling"),
    ("code", "dolly"),
    ("reading", "multiling"),
    ("dolly", "multiling"),
    ("code", "medical"),
    ("science", "reading"),
    ("dolly", "reading"),
    ("science", "chat"),
    ("medical", "dolly"),
    ("summarise", "multiling"),
    ("science", "writing"),
    ("science", "multiling"),
    ("maths", "summarise"),
    ("multiling", "writing"),
]

# The four variants of every pair: (method, norm-matched?)
VARIANTS = [("ties", False), ("ties", True), ("dare", False), ("dare", True)]


# =============================================================================
# 2. Build the list of jobs
# =============================================================================
# Each job is a dictionary: its tag (name), and the merge.py arguments needed to build it
# (None for the base model, which is evaluated straight from Hugging Face).


def merge_tag(a, b, method, norm, seed=0):
    """Must match the tag that merge.py gives the same merge."""
    label = method + ("_nm" if norm else "")
    return f"{a}+{b}__{label}__s{seed}"


# Base model, then each expert on its own (base + one LoRA update)
jobs = [{"tag": "base_run1", "merge_args": None}]

for expert in EXPERTS:
    jobs.append({"tag": f"{expert}__single", "merge_args": ["--a", expert]})

# The 120 main merges: every pair in every variant, pair by pair
for a, b in PAIRS:
    for method, norm in VARIANTS:
        merge_args = ["--a", a, "--b", b, "--method", method, "--seed", "0"]
        if norm:
            merge_args.append("--norm")
        jobs.append({"tag": merge_tag(a, b, method, norm), "merge_args": merge_args})

# Second base run, to check the evaluation adds no noise
jobs.append({"tag": "base_run2", "merge_args": None})

# Held-out pairs: each held-out expert with 3 pool experts chosen by
# random.Random(1).sample(pool10, 3), plus sql+finance. All 4 variants each (28 merges).
HELDOUT_PAIRS = [
    ("sql", "medical"),
    ("sql", "code"),
    ("sql", "summarise"),
    ("finance", "code"),
    ("finance", "reading"),
    ("finance", "multiling"),
    ("sql", "finance"),
]
for a, b in HELDOUT_PAIRS:
    for method, norm in VARIANTS:
        merge_args = ["--a", a, "--b", b, "--method", method, "--seed", "0"]
        if norm:
            merge_args.append("--norm")
        jobs.append({"tag": merge_tag(a, b, method, norm), "merge_args": merge_args})

# DARE seed repeats: first 3 pairs, seeds 1 and 2, raw and norm-matched (12 merges).
# Seed 0 is already in the main list; together they give the DARE noise floor.
for a, b in PAIRS[:3]:
    for seed in (1, 2):
        for norm in (False, True):
            merge_args = ["--a", a, "--b", b, "--method", "dare", "--seed", str(seed)]
            if norm:
                merge_args.append("--norm")
            jobs.append({"tag": merge_tag(a, b, "dare", norm, seed), "merge_args": merge_args})

if args.only:
    jobs = jobs[: args.only]


# =============================================================================
# 3. Helpers
# =============================================================================


def read_done():
    """Tags of models that have already been evaluated successfully."""
    if not os.path.exists(DONE_FILE):
        return set()
    with open(DONE_FILE) as f:
        return {line.strip() for line in f if line.strip()}


def append_line(path, text):
    """Append one line of text to a file, creating its folder if needed."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(text + "\n")


def run(command):
    """Run a command, show its output live, and return True if it succeeded (exit code 0)."""
    print("$", " ".join(command), flush=True)
    result = subprocess.run(command)
    return result.returncode == 0


# =============================================================================
# 4. Main loop
# =============================================================================

done = read_done()
todo = [job for job in jobs if job["tag"] not in done]

print(f"{len(jobs)} models in the list, {len(jobs) - len(todo)} already done, {len(todo)} to go.")
if args.dry_run:
    for job in jobs:
        status = "done" if job["tag"] in done else "todo"
        print(f"  [{status}] {job['tag']}")
    raise SystemExit

finished_minutes = []  # time taken by each model in this run, for the time estimate

for number, job in enumerate(todo, start=1):
    tag = job["tag"]
    start = time.time()
    print(f"\n{'=' * 70}\n[{number}/{len(todo)}] {tag}\n{'=' * 70}", flush=True)

    # Step 1: build the model (not needed for the base model)
    if job["merge_args"] is None:
        model_path = BASE_MODEL
    else:
        built_ok = run(["python", "src/merge.py", *job["merge_args"], "--out", args.tmp])
        model_path = os.path.join(args.tmp, tag)
        if not built_ok or not os.path.isdir(model_path):
            print(f"FAILED to build {tag}; moving on.")
            append_line(FAILED_FILE, f"{tag}\tbuild")
            continue

    # Step 2: evaluate it
    eval_command = ["python", "src/eval_model.py", "--path", model_path, "--tag", tag]
    if args.limit:
        eval_command += ["--limit", str(args.limit)]
    eval_ok = run(eval_command)

    # Step 3: delete the built model (keep only the logs)
    if job["merge_args"] is not None:
        shutil.rmtree(model_path, ignore_errors=True)

    # Step 4: record the result
    if eval_ok and not args.limit:
        append_line(DONE_FILE, tag)  # test runs (--limit) are never marked done
    elif not eval_ok:
        print(f"FAILED to evaluate {tag}; moving on.")
        append_line(FAILED_FILE, f"{tag}\teval")

    # Progress and estimated time left
    minutes = (time.time() - start) / 60
    finished_minutes.append(minutes)
    average = sum(finished_minutes) / len(finished_minutes)
    remaining_hours = average * (len(todo) - number) / 60
    print(
        f"{tag}: {minutes:.1f} min  |  average {average:.1f} min/model  |  "
        f"about {remaining_hours:.1f} h left",
        flush=True,
    )

print("\nSweep finished. Check results/sweep_failed.txt for any models to rerun.")
