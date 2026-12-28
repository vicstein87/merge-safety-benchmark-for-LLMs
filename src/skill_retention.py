"""
skill_retention.py - extension 5: how much of each expert's skill does a merge keep?

For every model it measures the loss (average negative log-likelihood per answer token) on a fixed set of
examples from expert datasets, using only the answer tokens, as in training:
    base model        all 12 expert datasets
    single experts    all 12 datasets (own task = what the expert learned; others = side effects)
    merges            the two datasets of the pair
Skill retention of a merge on expert a's task (computed later, in R):
    R_a = (L_base,a - L_merge,a) / (L_base,a - L_expert_a,a)
    1 = as good as the expert alone, 0 = no better than the base model, < 0 = worse than the base model.
Note: the examples come from each expert's training data (every 50th of the 5,000), so this measures how
much of what the expert LEARNED survives merging, not generalisation to new data.

Each model is built with merge.py (same code as the sweep), evaluated, and deleted. Results are appended
to the output CSV after every model, and finished (model, dataset) rows are skipped, so the script can be
restarted after a Colab disconnect.

Usage (repo root on Colab, GPU runtime; about 2 min per merge on an L4):
    python src/skill_retention.py --out-csv /content/drive/MyDrive/merge-safety/ext/results/skill_loss.csv
    python src/skill_retention.py --tags base_run1 maths__single --n 10    # quick test
"""

import argparse
import csv
import gc
import json
import os
import shutil
import subprocess
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "meta-llama/Llama-3.2-3B-Instruct"
DATE = "26 Jul 2024"  # same chat-template date as train_expert.py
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

parser = argparse.ArgumentParser(
    description="Expert-skill retention of merges (loss on expert data)."
)
parser.add_argument(
    "--merges", default="results/merges.csv", help="the list of models is read from here"
)
parser.add_argument("--base", default=BASE_MODEL)
parser.add_argument("--tags", nargs="*", default=None, help="only these models")
parser.add_argument("--n", type=int, default=100, help="examples per expert dataset")
parser.add_argument("--max-len", type=int, default=1024)
parser.add_argument("--batch", type=int, default=8)
parser.add_argument("--tmp", default="/content/merged")
parser.add_argument("--out-csv", default="results/skill_loss.csv")
args = parser.parse_args()
torch.set_grad_enabled(False)
start = time.time()


def log(msg):
    print(f"[{(time.time() - start) / 60:6.1f} min] {msg}", flush=True)


# =============================================================================
# 1. Which models, in which order
# =============================================================================


def model_list():
    """base, the 12 single experts, then every merge in sweep order (main pairs first)."""
    tags = ["base"] + [f"{e}__single" for e in EXPERTS]
    with open(args.merges) as f:
        for row in csv.DictReader(f):
            if row["expert_b"] and row["tag"] not in tags:
                tags.append(row["tag"])
    if args.tags:
        wanted = ["base" if t.startswith("base") else t for t in args.tags]
        tags = [t for t in tags if t in wanted]
    return tags


def merge_args(tag):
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
    return out + (["--norm"] if method.endswith("_nm") else [])


def datasets_for(tag):
    if tag == "base" or tag.endswith("__single"):
        return EXPERTS
    return tag.split("__")[0].split("+")


done = set()
if os.path.exists(args.out_csv):
    with open(args.out_csv) as f:
        done = {(r["tag"], r["dataset"]) for r in csv.DictReader(f)}


# =============================================================================
# 2. Examples: every 50th line of each expert file, first user -> assistant exchange
#    (multi-turn chat examples are cut after their first answer, the same way for every model)
# =============================================================================

tokenizer = AutoTokenizer.from_pretrained(args.base, token=os.environ.get("HF_TOKEN"))
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


def encode(messages):
    """Token ids for one exchange, and labels that keep only the answer tokens."""
    user, answer = messages[0], messages[1]
    prompt = tokenizer.apply_chat_template(
        [user], tokenize=False, add_generation_prompt=True, date_string=DATE
    )
    full = tokenizer.apply_chat_template([user, answer], tokenize=False, date_string=DATE)
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tokenizer(full, add_special_tokens=False)["input_ids"][: args.max_len]
    labels = [-100] * min(len(p_ids), len(f_ids)) + f_ids[len(p_ids) :]
    return f_ids, labels


examples = {}
for e in EXPERTS:
    with open(os.path.join("data", f"expert_{e}.jsonl")) as f:
        lines = f.readlines()
    step = max(1, len(lines) // args.n)
    chosen = [json.loads(lines[i])["messages"] for i in range(0, len(lines), step)][: args.n]
    encoded = [
        encode(m)
        for m in chosen
        if len(m) >= 2 and m[0]["role"] == "user" and m[1]["role"] == "assistant"
    ]
    examples[e] = [
        x for x in encoded if any(l != -100 for l in x[1])
    ]  # need at least one answer token
log(f"examples ready: {', '.join(f'{e} {len(v)}' for e, v in examples.items())}")


# =============================================================================
# 3. Loss of a model on one dataset (answer tokens only)
# =============================================================================


def dataset_loss(model, items):
    total_nll, total_tokens = 0.0, 0
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))  # similar lengths together
    for i in range(0, len(order), args.batch):
        batch = [items[j] for j in order[i : i + args.batch]]
        width = max(len(ids) for ids, _ in batch)
        ids = torch.full((len(batch), width), tokenizer.pad_token_id)
        lab = torch.full((len(batch), width), -100)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for k, (x, y) in enumerate(batch):  # right padding
            ids[k, : len(x)], lab[k, : len(y)], mask[k, : len(x)] = (
                torch.tensor(x),
                torch.tensor(y),
                1,
            )
        ids, lab, mask = ids.to(model.device), lab.to(model.device), mask.to(model.device)
        logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
        target = lab[:, 1:]
        nll = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            target.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        total_nll += nll.item()
        total_tokens += (target != -100).sum().item()
    return total_nll / total_tokens, total_tokens


# =============================================================================
# 4. Main loop
# =============================================================================

dtype = (
    torch.bfloat16
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    else torch.float16
)
device = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
tags = model_list()
log(f"{len(tags)} models; {len(done)} (model, dataset) results already saved")

for number, tag in enumerate(tags, start=1):
    todo = [d for d in datasets_for(tag) if (tag, d) not in done]
    if not todo:
        continue
    t0 = time.time()
    if tag == "base":
        path = args.base
    else:
        path = os.path.join(args.tmp, tag)
        built = subprocess.run(
            [sys.executable, "src/merge.py", *merge_args(tag), "--out", args.tmp],
            stdout=subprocess.DEVNULL,
        )
        if built.returncode != 0 or not os.path.isdir(path):
            log(f"[{number}/{len(tags)}] {tag}: FAILED to build, skipping")
            continue
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=dtype, device_map=device, token=os.environ.get("HF_TOKEN")
    )
    model.eval()
    rows = []
    for d in todo:
        loss, n_tokens = dataset_loss(model, examples[d])
        rows.append(
            {
                "tag": tag,
                "dataset": d,
                "loss": round(loss, 6),
                "answer_tokens": n_tokens,
                "n_examples": len(examples[d]),
            }
        )
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if tag != "base":
        shutil.rmtree(path, ignore_errors=True)

    is_new = not os.path.exists(args.out_csv)
    with open(args.out_csv, "a", newline="") as f:  # saved after every model
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        if is_new:
            writer.writeheader()
        writer.writerows(rows)
    done |= {(tag, r["dataset"]) for r in rows}
    log(
        f"[{number}/{len(tags)}] {tag}: "
        + ", ".join(f"{r['dataset']} {r['loss']:.3f}" for r in rows[:3])
        + (" ..." if len(rows) > 3 else "")
        + f"  ({(time.time() - t0) / 60:.1f} min)"
    )

log(f"finished; results in {args.out_csv}")
