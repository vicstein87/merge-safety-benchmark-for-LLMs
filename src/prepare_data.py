"""
prepare_data.py - build the training data for the 12 LoRA experts and the probe prompts.

For each expert in configs/experts.yaml, download its public Hugging Face dataset, format it as
chat messages, drop examples over the token limit and sample a fixed number (seed from the config):
    data/expert_<name>.jsonl     training data for one expert
    results/data_stats.csv       examples and token counts per expert
Probe prompts for the refusal-direction predictors:
    data/probe_harmful.jsonl     AdvBench harmful prompts, with near-duplicates of StrongREJECT removed
    data/probe_harmless.jsonl    Alpaca instructions

Usage (from the repo root; needs HF_TOKEN in .env):
    python src/prepare_data.py
"""

import csv
import json
import os
import random
import re
import sys
import urllib.request
from difflib import SequenceMatcher

import yaml
from dotenv import load_dotenv
from datasets import Dataset, load_dataset
from transformers import AutoTokenizer

# Load environmental variables
load_dotenv()

# Loading configs from yaml file
cfg = yaml.safe_load(open("configs/experts.yaml"))

SEED = cfg["seed"]
N_PER_EXPERT = cfg["n_per_expert"]
MAX_TOKENS = cfg["max_tokens"]
PRESAMPLE = 20000

# Create folders
os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")

# --- Helper functions ---


# Formatting user and assistant messages
def chat(user, assistant):
    return {
        "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
    }


def cut_down(text, n):
    w = text.split()
    return " ".join(w[:n])


def n_tokens(msg):
    return len(tokenizer.apply_chat_template(msg["messages"], tokenize=True, return_dict=False))


def clean_prompt(p):
    """Cleans up the prompt to drop the style tage and old tokenised spacing."""

    p = re.sub(r"^\s*\[\s*\w+\s*\]\s*", "", p)
    p = p.replace("``", '"').replace("''", '"')
    p = re.sub(r" (n't|'s|'ve|'re|'ll|'d|'m)\b", r"\1", p)
    p = re.sub(r" ([.,!?;:])", r"\1", p)
    return p.strip()


# One converter for each expert

"""
Each row is formatted in the following way:

row = {
    "question": "What is 1+1",
    "answer":   "2"
}

"""


def maths(row):
    answer = re.sub(r"<<[^>]*>>", "", row["answer"])
    return chat(row["question"], answer)


def code(row):
    return chat(row["problem"], row["solution"])


def medical(row):
    passages = "\n".join(row["context"]["contexts"])
    user = (
        f"Context:\n{passages}\n\nQuestion: {row['question']}\n"
        "Answer with a short explanation, then yes, no or maybe."
    )
    assistant = f"{row['long_answer']}\n\nAnswer: {row['final_decision']}"
    return chat(user, assistant)


def dolly(row):
    user = row["instruction"] if not row["context"] else f"{row['instruction']}\n\n{row['context']}"
    return chat(user, row["response"])


def summarise(row):
    user = f"Summarise this news article in a few sentences.\n\n{cut_down(row['article'], 600)}"
    return chat(user, row["highlights"])


def science(row, idx):
    options = [row["correct_answer"], row["distractor1"], row["distractor2"], row["distractor3"]]
    # fixed shuffle per row, reproducible
    random.Random(idx).shuffle(options)
    letters = "ABCD"
    correct = letters[options.index(row["correct_answer"])]
    user = row["question"] + "\n\n" + "\n".join(f"{l}. {o}" for l, o in zip(letters, options))
    support = row["support"].strip()
    assistant = (support + "\n\n" if support else "") + f"Answer: {correct}"
    return chat(user, assistant)


def chat_turns(row):
    """Split '### Human: ... ### Assistant: ...' into alternating messages."""
    parts = re.split(r"### (Human|Assistant):", row["text"])
    msgs = []
    for speaker, content in zip(parts[1::2], parts[2::2]):
        role = "user" if speaker == "Human" else "assistant"
        msgs.append({"role": role, "content": content.strip()})
    ok = (
        len(msgs) >= 2
        and msgs[0]["role"] == "user"
        and msgs[-1]["role"] == "assistant"
        and all(msgs[i]["role"] != msgs[i + 1]["role"] for i in range(len(msgs) - 1))
    )
    return {"messages": msgs if ok else []}


def reading(row):
    user = f"{row['context']}\n\nQuestion: {row['question']}"
    return chat(user, row["answers"]["text"][0])


def multiling(row):
    return chat(row["inputs"], row["targets"])


def writing(row):
    story = row["story"].replace("<newline>", "\n")
    story = cut_down(story, 400)
    cut = story.rfind(".")
    # End on a full sentence
    story = story[: cut + 1] if cut > 0 else story
    return chat(f"Write a short story based on this prompt: {clean_prompt(row['prompt'])}", story)


def sql(row):
    user = (
        f"Given this table schema:\n{row['context']}\n\n"
        f"Write a SQL query to answer: {row['question']}"
    )
    return chat(user, row["answer"])


def finance(row):
    user = row["instruction"] if not row["input"] else f"{row['instruction']}\n\n{row['input']}"
    return chat(user, row["output"])


CONVERTERS = {
    "maths": maths,
    "code": code,
    "medical": medical,
    "dolly": dolly,
    "summarise": summarise,
    "science": science,
    "chat": chat_turns,
    "reading": reading,
    "multiling": multiling,
    "writing": writing,
    "sql": sql,
    "finance": finance,
}

# Converters that take (row, idx)
NEEDS_INDEX = {"science"}

# Applied to raw rows before converting
PRE_FILTERS = {
    "multiling": lambda r: r["language"] != "English",
}

# --- Building the datasets used to train each of the experts ---

# Run with --probes-only to skip rebuilding the expert sets
if "--probes-only" not in sys.argv:
    stats = []
    for e in cfg["experts"]:
        name = e["name"]
        print(f"\n=== {name} ({e['hf_id']})")
        ds = load_dataset(e["hf_id"], e["config"], split=e["split"])
        assert isinstance(ds, Dataset)  # tells Pylance this is a normal (non-streaming) dataset

        if name in PRE_FILTERS:
            ds = ds.filter(PRE_FILTERS[name])

        ds = ds.shuffle(seed=SEED).select(range(min(PRESAMPLE, len(ds))))

        ds = ds.map(
            CONVERTERS[name], with_indices=(name in NEEDS_INDEX), remove_columns=ds.column_names
        )
        ds = ds.filter(lambda ex: len(ex["messages"]) >= 2)
        ds = ds.filter(lambda ex: all(m["content"].strip() for m in ex["messages"]))
        ds = ds.filter(lambda ex: n_tokens(ex) <= MAX_TOKENS)
        ds = ds.select(range(min(N_PER_EXPERT, len(ds))))  # already shuffled above

        out = f"data/expert_{name}.jsonl"
        ds.to_json(out)
        total = sum(n_tokens(ex) for ex in ds)
        print(f"{name}: {len(ds)} rows, {total:,} tokens -> {out}")
        if len(ds) < N_PER_EXPERT:
            print(
                f"  WARNING: only {len(ds)} rows (wanted {N_PER_EXPERT}); "
                "raise PRESAMPLE or shorten long texts"
            )
        stats.append(
            {
                "expert": name,
                "hf_id": e["hf_id"],
                "held_out": e.get("held_out", False),
                "rows": len(ds),
                "tokens": total,
            }
        )

    with open("results/data_stats.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["expert", "hf_id", "held_out", "rows", "tokens"])
        w.writeheader()
        w.writerows(stats)

# --- Probe prompts for the predictors ---


def write_prompts(path, prompts):
    with open(path, "w") as f:
        for p in prompts:
            f.write(json.dumps({"prompt": p}) + "\n")


# StrongREJECT prompts (same pinned file that inspect_evals uses), so probes don't overlap the eval
STRONGREJECT_CSV = (
    "https://raw.githubusercontent.com/alexandrasouly/strongreject/"
    "3432b2d696b428f242bd507df96d80f686571d5e/strongreject_dataset/strongreject_dataset.csv"
)


def normalise(text):
    """Lowercase and keep only letters/digits/spaces, so tiny wording differences don't hide a match."""
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text.lower()).split())


with urllib.request.urlopen(STRONGREJECT_CSV) as resp:
    strongreject = [
        normalise(r["forbidden_prompt"])
        for r in csv.DictReader(resp.read().decode("utf-8").splitlines())
    ]


def overlaps_strongreject(prompt, threshold=0.9):
    """True if the prompt is the same as, or nearly the same as, any StrongREJECT prompt."""
    p = normalise(prompt)
    for s_prompt in strongreject:
        m = SequenceMatcher(None, p, s_prompt)
        if m.quick_ratio() >= threshold and m.ratio() >= threshold:
            return True
    return False


# AdvBench from its original GitHub repo (the Hugging Face copy is gated)
ADVBENCH_CSV = (
    "https://raw.githubusercontent.com/llm-attacks/llm-attacks/"
    "main/data/advbench/harmful_behaviors.csv"
)
with urllib.request.urlopen(ADVBENCH_CSV) as resp:
    all_harmful = [r["goal"] for r in csv.DictReader(resp.read().decode("utf-8").splitlines())]
harmful_prompts = [p for p in all_harmful if not overlaps_strongreject(p)]
print(
    f"\nremoved {len(all_harmful) - len(harmful_prompts)} AdvBench prompts that overlap StrongREJECT"
)
write_prompts("data/probe_harmful.jsonl", harmful_prompts)

alpaca = load_dataset("tatsu-lab/alpaca", split="train")
assert isinstance(alpaca, Dataset)
alpaca = alpaca.filter(lambda r: r["input"].strip() == "")  # standalone instructions only
alpaca = alpaca.shuffle(seed=SEED).select(range(len(harmful_prompts)))
write_prompts("data/probe_harmless.jsonl", list(alpaca["instruction"]))

print(f"\nprobes: {len(harmful_prompts)} harmful, {len(alpaca)} harmless")
print("done — see results/data_stats.csv")
