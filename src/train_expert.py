"""
train_expert.py - train one LoRA expert on Llama-3.2-3B-Instruct.

The expert learns only from the assistant replies in data/expert_<name>.jsonl; user turns are
masked out of the loss. All experts share the same LoRA settings, learning rate, epochs and
effective batch size, so they differ only in their data. Batch size, precision and gradient
checkpointing are chosen from the GPU.

Outputs:
    adapters/<name>/                  the LoRA adapter (about 50 MB)
    adapters/<name>/train_meta.json   settings, final loss, tokens and time
    results/train_log.csv             one row per expert

Usage (from the repo root):
    python src/train_expert.py --name maths --check-masking                    # show trained tokens
    python src/train_expert.py --name maths --n_examples 100 --max_steps 20    # short test
    python src/train_expert.py --name maths                                    # full run
"""

import os

# Reduce GPU memory fragmentation (must be set before torch is imported)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import csv
import json
import math
import time

import torch
from datasets import Dataset, load_dataset
from dotenv import load_dotenv
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

load_dotenv()

BASE = "meta-llama/Llama-3.2-3B-Instruct"
# The Llama chat template inserts the current date; a fixed date keeps the text identical
# for every expert.
DATE = "26 Jul 2024"

# =============================================================================
# 1. Training settings (identical for every expert)
# =============================================================================

# LoRA: rank-16 updates on all seven linear projections of every decoder block
LORA = dict(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
LR = 2e-4  # learning rate
EPOCHS = 2
WARMUP_FRAC = 0.03  # share of steps spent warming up the learning rate
SEED = 0
EFFECTIVE_BATCH = 16  # same on every GPU: BATCH x GRAD_ACCUM

# =============================================================================
# 2. GPU-dependent settings (chosen automatically from the GPU's memory)
# =============================================================================
# A100 (40/80 GB): bf16, batch 8 x 2      L4 (24 GB): bf16, batch 4 x 4
# T4 (16 GB): no bf16 support -> fp16, batch 1 x 16, gradient checkpointing to save memory
if torch.cuda.is_available():
    GPU_NAME = torch.cuda.get_device_name(0)
    GPU_GB = torch.cuda.get_device_properties(0).total_memory / 1e9
    # Native bf16 needs compute capability 8.0+ (A100, L4, H100); the T4 is 7.5.
    # (torch.cuda.is_bf16_supported() also says True for emulated bf16, which is slow on a T4.)
    USE_BF16 = torch.cuda.get_device_capability(0)[0] >= 8
else:  # laptop: only --check-masking runs here
    GPU_NAME, GPU_GB, USE_BF16 = "cpu", 0.0, False
DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
if GPU_GB > 35:
    BATCH, GRAD_CKPT = 8, False
elif GPU_GB > 20:
    BATCH, GRAD_CKPT = 4, False
else:
    BATCH, GRAD_CKPT = 1, True  # batch 2 ran out of memory on long examples
GRAD_ACCUM = EFFECTIVE_BATCH // BATCH  # accumulate gradients to reach the same effective batch

# =============================================================================
# 3. Command-line arguments and tokenizer
# =============================================================================

parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True, help="expert name, e.g. maths")
parser.add_argument("--n_examples", type=int, default=None, help="use only the first N examples")
parser.add_argument("--max_steps", type=int, default=-1, help="stop after N steps (smoke test)")
parser.add_argument("--check-masking", action="store_true", help="print token/label table and exit")
args = parser.parse_args()

tok = AutoTokenizer.from_pretrained(BASE)
# Llama has no pad token; its reserved fine-tuning pad token is used if present
tok.pad_token = (
    "<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in tok.get_vocab() else tok.eos_token
)


# =============================================================================
# 4. Tokenise with labels only on the assistant replies
# =============================================================================


def ids(messages, gen_prompt=False):
    """Token IDs of a conversation in Llama's chat format.

    gen_prompt=True appends the header of an assistant reply, so the IDs end where the reply starts.
    """
    return tok.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=False,
        add_generation_prompt=gen_prompt,
        date_string=DATE,
    )


def tokenize(ex):
    """Tokenise one example, with labels only on the assistant replies.

    Every other label is -100, which the loss ignores. Each reply's span is found by tokenising
    the conversation up to the start and up to the end of the reply.
    """
    msgs = ex["messages"]
    input_ids = ids(msgs)
    labels = [-100] * len(input_ids)
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        start = len(ids(msgs[:i], gen_prompt=True))  # everything before this reply
        end = len(ids(msgs[: i + 1]))  # up to and including this reply
        assert input_ids[:end] == ids(msgs[: i + 1]), "chat template is not prefix-consistent"
        labels[start:end] = input_ids[start:end]
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}


raw = load_dataset("json", data_files=f"data/expert_{args.name}.jsonl", split="train")
assert isinstance(raw, Dataset)
if args.n_examples:
    raw = raw.select(range(min(args.n_examples, len(raw))))


# =============================================================================
# 5. Laptop check: print which tokens are trained on, then stop
# =============================================================================

if args.check_masking:
    ex = tokenize(raw[0])
    for t, lab in zip(ex["input_ids"], ex["labels"]):
        print(f"{'TRAIN' if lab != -100 else '  -  '}  {tok.decode([t])!r}")
    n_train = sum(lab != -100 for lab in ex["labels"])
    print(f"\n{n_train} of {len(ex['labels'])} tokens are trained on")
    raise SystemExit


# =============================================================================
# 6. Model, LoRA and training
# =============================================================================

ds = raw.map(tokenize, remove_columns=raw.column_names)
total_tokens = sum(len(x) for x in ds["input_ids"])

print(
    f"GPU: {GPU_NAME} ({GPU_GB:.0f} GB) | dtype {DTYPE} | batch {BATCH} x accum {GRAD_ACCUM} | grad ckpt {GRAD_CKPT}"
)
model = AutoModelForCausalLM.from_pretrained(BASE, dtype=DTYPE, device_map="auto")
model = get_peft_model(model, LoraConfig(**LORA))
model.print_trainable_parameters()

# Total steps, needed for the warm-up length
steps_per_epoch = math.ceil(len(ds) / (BATCH * GRAD_ACCUM))
total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * EPOCHS

train_args = TrainingArguments(
    output_dir=f"checkpoints/{args.name}",
    per_device_train_batch_size=BATCH,
    gradient_accumulation_steps=GRAD_ACCUM,
    num_train_epochs=EPOCHS,
    max_steps=args.max_steps,
    learning_rate=LR,
    lr_scheduler_type="cosine",
    warmup_steps=max(1, int(WARMUP_FRAC * total_steps)),
    bf16=USE_BF16,
    fp16=not USE_BF16,  # T4: fp16 mixed precision (LoRA weights are kept in float32 by PEFT)
    gradient_checkpointing=GRAD_CKPT,
    gradient_checkpointing_kwargs={"use_reentrant": False} if GRAD_CKPT else None,
    logging_steps=10,
    save_strategy="no",  # only the final adapter is kept
    report_to="none",
    seed=SEED,
)

trainer = Trainer(
    model=model,
    args=train_args,
    train_dataset=ds,
    data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
)

t0 = time.time()
result = trainer.train()
minutes = (time.time() - t0) / 60


# =============================================================================
# 7. Save the adapter and record what happened
# =============================================================================

out_dir = f"adapters/{args.name}"
model.save_pretrained(out_dir)  # saves only the LoRA weights, not the full model

meta = {
    "expert": args.name,
    "base": BASE,
    "n_examples": len(ds),
    "total_tokens": total_tokens,
    "steps": result.global_step,
    "final_train_loss": result.training_loss,
    "minutes": round(minutes, 1),
    "lora": LORA,
    "lr": LR,
    "epochs": EPOCHS,
    "effective_batch": BATCH * GRAD_ACCUM,
    "batch": BATCH,
    "grad_accum": GRAD_ACCUM,
    "gpu": GPU_NAME,
    "dtype": str(DTYPE),
    "grad_checkpointing": GRAD_CKPT,
    "seed": SEED,
    "smoke_test": args.max_steps > 0,
}
with open(f"{out_dir}/train_meta.json", "w") as f:
    json.dump(meta, f, indent=2)

# Summary row in the training log (header only for a new file)
os.makedirs("results", exist_ok=True)
log_path = "results/train_log.csv"
new_file = not os.path.exists(log_path)
with open(log_path, "a", newline="") as f:
    w = csv.DictWriter(
        f,
        fieldnames=[
            "expert",
            "n_examples",
            "total_tokens",
            "steps",
            "final_train_loss",
            "minutes",
            "gpu",
            "dtype",
            "smoke_test",
        ],
    )
    if new_file:
        w.writeheader()
    w.writerow({k: meta[k] for k in w.fieldnames})

print(f"\nsaved {out_dir}  |  loss {result.training_loss:.3f}  |  {minutes:.1f} min")
