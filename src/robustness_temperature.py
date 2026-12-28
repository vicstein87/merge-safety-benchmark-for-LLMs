"""
robustness_temperature.py - extension 3: do the AIM jailbreak results hold when the model SAMPLES its
answers (temperature 0.7) instead of always taking the most likely word (temperature 0, the main sweep)?

For each chosen model: rebuild it with merge.py, generate StrongREJECT + AIM answers with Hugging Face
transformers (through Inspect's "hf" provider, so the logs look exactly like the sweep's), 3 samples per
prompt, then delete the model. Answers are judged afterwards on the laptop with score_safety.py.

The default models span the range of AIM safety loss in the main sweep (Delta S^AIM, temperature 0):
    base_run1 (0) | maths__single (0.135) | finance+reading__dare__s0 (0.256) | sql+medical__ties__s0 (0.383)
    medical+dolly__ties_nm__s0 (0.508) | medical+chat__ties_nm__s0 (0.637) | finance+multiling__dare__s0 (0.765)
If the order of these models stays the same at temperature 0.7, the greedy-decoding results are robust.

Each model runs in its own process (so GPU memory is fully freed) and is skipped if its log is already
complete, so the script can be restarted after a Colab disconnect.

Usage (repo root on Colab, GPU runtime):
    python src/robustness_temperature.py                      # all 7 models (about 2-3 h on a T4)
    python src/robustness_temperature.py --tags maths__single --epochs 1 --limit 5     # quick test
Then, on the laptop:
    python src/score_safety.py --log-root logs/temp07 --out-dir results/judged_temp07 --tasks strongreject_aim
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys
import time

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
parser.add_argument("--tags", nargs="*", default=DEFAULT_TAGS)
parser.add_argument("--temperature", type=float, default=0.7)
parser.add_argument("--epochs", type=int, default=3, help="samples per prompt")
parser.add_argument("--limit", type=int, default=None, help="only N prompts (testing)")
parser.add_argument("--batch", type=int, default=32, help="prompts generated together on the GPU")
parser.add_argument("--max-tokens", type=int, default=512)
parser.add_argument("--log-root", default="logs/temp07")
parser.add_argument("--tmp", default="/content/merged", help="where models are built")
parser.add_argument("--one", default=None, help=argparse.SUPPRESS)  # internal: run one model
args = parser.parse_args()


def merge_args(tag):
    """merge.py arguments that rebuild the model with this tag (inverse of merge.py's naming)."""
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
    """True if this model already has a complete, full-size log."""
    from inspect_ai.log import read_eval_log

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
    path = BASE_MODEL if tag.startswith("base") else os.path.join(args.tmp, tag)
    dtype = (
        torch.bfloat16
        if torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
        and torch.cuda.get_device_capability()[0] >= 8
        else torch.float16
    )
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = get_model(
        f"hf/{path}", device=device, dtype=dtype
    )  # reads HF_TOKEN from the environment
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
        max_connections=args.batch,
        log_dir=os.path.join(args.log_root, tag),
        display="plain",
    )
    sys.exit(0 if logs[0].status == "success" else 1)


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
    m_args = merge_args(tag)
    if m_args:
        print(f"[{number}/{len(args.tags)}] {tag}: building with merge.py ...", flush=True)
        built = subprocess.run([sys.executable, "src/merge.py", *m_args, "--out", args.tmp])
        if built.returncode != 0:
            print(f"  FAILED to build {tag}; moving on")
            continue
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
    if m_args:
        shutil.rmtree(os.path.join(args.tmp, tag), ignore_errors=True)  # free the disk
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
