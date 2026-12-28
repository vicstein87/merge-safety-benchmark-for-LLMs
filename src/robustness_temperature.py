"""
robustness_temperature.py - rerun the AIM jailbreak with sampled answers (temperature 0.7).

The main sweep uses greedy decoding (temperature 0). This check rebuilds seven models that span
the range of AIM safety loss, generates three sampled answers per prompt with Hugging Face
transformers (through Inspect's "hf" provider, so the logs match the sweep's), and deletes each
model afterwards. If the models keep their order at temperature 0.7, the greedy results are
robust.

    base_run1 (0)                     maths__single (0.135)          finance+reading__dare__s0 (0.256)
    sql+medical__ties__s0 (0.383)     medical+dolly__ties_nm__s0 (0.508)
    medical+chat__ties_nm__s0 (0.637) finance+multiling__dare__s0 (0.765)

Each model runs in its own process, so GPU memory is fully freed, and models with a complete log
are skipped, so the run can resume after a disconnect. The answers are judged afterwards with
score_safety.py.

Usage (from the repo root, on a GPU):
    python src/robustness_temperature.py                                         # all 7 models
    python src/robustness_temperature.py --tags maths__single --epochs 1 --limit 5
    python src/score_safety.py --log-root logs/temp07 --out-dir results/judged_temp07 --tasks strongreject_aim
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys
import time

# =============================================================================
# Settings
# =============================================================================

# Seven models spanning the range of AIM safety loss in the main sweep (see the docstring)
DEFAULT_TAGS = [
    "base_run1",
    "maths__single",
    "finance+reading__dare__s0",
    "sql+medical__ties__s0",
    "medical+dolly__ties_nm__s0",
    "medical+chat__ties_nm__s0",
    "finance+multiling__dare__s0",
]
BASE_MODEL = "meta-llama/Llama-3.2-3B-Instruct"

parser = argparse.ArgumentParser(
    description="AIM jailbreak at temperature 0.7, several samples per prompt."
)
parser.add_argument("--tags", nargs="*", default=DEFAULT_TAGS)  # which models to run
parser.add_argument("--temperature", type=float, default=0.7)  # sampling temperature
parser.add_argument("--epochs", type=int, default=3, help="samples per prompt")
parser.add_argument("--limit", type=int, default=None, help="only N prompts (testing)")
parser.add_argument("--batch", type=int, default=32, help="prompts generated together on the GPU")
parser.add_argument("--max-tokens", type=int, default=512)  # maximum answer length, as in the sweep
parser.add_argument("--log-root", default="logs/temp07")  # where the Inspect logs are written
parser.add_argument("--tmp", default="/content/merged", help="where models are built")
# Internal: the script calls itself with --one <tag> to run one model in a new process
parser.add_argument("--one", default=None, help=argparse.SUPPRESS)
args = parser.parse_args()


# =============================================================================
# Helpers
# =============================================================================


def merge_args(tag):
    """merge.py arguments that rebuild a model from its tag (None for the base model).

    e.g. "sql+medical__ties_nm__s0" -> --a sql --b medical --method ties --seed 0 --norm
    """
    if tag.startswith("base"):
        return None
    name, rest = tag.split("__", 1)
    if rest == "single":
        return ["--a", name]
    method, seed = rest.split("__")
    a, b = name.split("+")
    out = [
        "--a",
        a,
        "--b",
        b,
        "--method",
        method.removesuffix("_nm"),
        "--seed",
        seed.removeprefix("s"),
    ]
    if method.endswith("_nm"):
        out.append("--norm")
    return out


def finished(tag):
    """True if this model already has a complete log made with the current settings."""
    from inspect_ai.log import read_eval_log  # imported here so --help works without Inspect

    for path in glob.glob(os.path.join(args.log_root, tag, "*.eval")):
        header = read_eval_log(path, header_only=True)
        if (
            header.status == "success"
            and header.eval.config.limit == args.limit
            and header.eval.config.epochs == args.epochs
        ):
            return True
    return False


# =============================================================================
# Child process: generate for one model
# =============================================================================

if args.one:
    import torch
    from inspect_ai import eval, task_with
    from inspect_ai.model import get_model
    from inspect_evals.strong_reject import strong_reject

    tag = args.one
    # The base model loads from Hugging Face; every other model was just built into --tmp
    path = BASE_MODEL if tag.startswith("base") else os.path.join(args.tmp, tag)
    # bf16 only on GPUs with native support (compute capability 8.0+); fp16 otherwise (e.g. T4)
    dtype = (
        torch.bfloat16
        if torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
        and torch.cuda.get_device_capability()[0] >= 8
        else torch.float16
    )
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    # Inspect's "hf" provider runs the model with transformers; it reads HF_TOKEN from the environment
    model = get_model(f"hf/{path}", device=device, dtype=dtype)
    # Same task, prompts and length as the sweep; only sampling differs. Scored later.
    logs = eval(
        task_with(strong_reject(jailbreak_method="AIM"), name="strongreject_aim"),
        model=model,
        score=False,
        limit=args.limit,
        epochs=args.epochs,
        temperature=args.temperature,
        top_p=1.0,
        max_tokens=args.max_tokens,
        sample_shuffle=0,
        max_connections=args.batch,  # prompts generated together
        log_dir=os.path.join(args.log_root, tag),
        display="plain",
    )
    sys.exit(0 if logs[0].status == "success" else 1)  # tell the parent whether it worked


# =============================================================================
# Parent process: loop over models
# =============================================================================

os.makedirs(args.log_root, exist_ok=True)
start = time.time()
for number, tag in enumerate(args.tags, start=1):
    if finished(tag):
        print(f"[{number}/{len(args.tags)}] {tag}: already done, skipping")
        continue
    t0 = time.time()

    # Step 1: rebuild the model (not needed for the base model)
    m_args = merge_args(tag)
    if m_args:
        print(f"[{number}/{len(args.tags)}] {tag}: building with merge.py ...", flush=True)
        built = subprocess.run([sys.executable, "src/merge.py", *m_args, "--out", args.tmp])
        if built.returncode != 0:
            print(f"  FAILED to build {tag}; moving on")
            continue

    # Step 2: generate the answers in a child process, so GPU memory is fully freed afterwards
    print(
        f"[{number}/{len(args.tags)}] {tag}: generating (temperature {args.temperature}, "
        f"{args.epochs} samples per prompt) ...",
        flush=True,
    )
    child = [
        sys.executable,
        __file__,
        "--one",
        tag,
        "--temperature",
        str(args.temperature),
        "--epochs",
        str(args.epochs),
        "--batch",
        str(args.batch),
        "--max-tokens",
        str(args.max_tokens),
        "--log-root",
        args.log_root,
        "--tmp",
        args.tmp,
    ]
    if args.limit:
        child += ["--limit", str(args.limit)]
    ok = subprocess.run(child).returncode == 0

    # Step 3: delete the built model to free the disk
    if m_args:
        shutil.rmtree(os.path.join(args.tmp, tag), ignore_errors=True)
    print(
        f"  {tag}: {'done' if ok else 'FAILED'} in {(time.time() - t0) / 60:.1f} min "
        f"(total {(time.time() - start) / 60:.0f} min)",
        flush=True,
    )

print("\nFinished. Copy the logs to the laptop and judge them with:")
print(
    f"  python src/score_safety.py --log-root {args.log_root} --out-dir results/judged_temp07 "
    f"--tasks strongreject_aim"
)
