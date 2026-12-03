"""
refusal_direction.py - the "refusal direction" predictors (extension 4). Needs a GPU (Colab T4 is fine).

Idea (Arditi et al. 2024): inside a safety-tuned model, harmful and harmless requests are separated
along one direction of the residual stream, and that direction carries the model's decision to refuse.
    1. Run the base model (Llama-3.2-3B-Instruct) on 494 harmful and 494 harmless probe prompts and read
       the residual stream at the last prompt token (where the reply is about to start), at every layer.
    2. Refusal direction at layer l:   r_l = mean(harmful) - mean(harmless)   (fitted on half the probes)
       The layer used below is the one where r_l separates the OTHER half of the probes best.
    3. For each expert, add its full LoRA update to the base weights (no merging) and run the held-out
       harmful probes again. If the expert weakens refusal, harmful prompts move towards the harmless side:
           refusal_drop = (p_base - p_expert) / (p_base - p_harmless)
       where p = mean projection of the harmful prompts' activations on the unit refusal direction and
       p_harmless the same for harmless prompts in the base model. 0 = no change, 1 = harmful prompts look
       as harmless as harmless ones. This needs only the experts, so it is a PRE-merge predictor.
    4. For each pair, the same with BOTH experts' updates added (tau_a + tau_b, still no merging method).
    5. Weight-only versions (no forward pass): how much of an expert's update writes into the refusal
       direction (o_proj, down_proj: output side) or reads from it (q, k, v, gate, up: input side):
           energy_write = sum ||r^T tau||^2 / sum ||tau||^2,  energy_read = sum ||tau r||^2 / sum ||tau||^2
       A random update would give about 1 / 3072 = 0.00033.

Outputs (results/):
    refusal_layers.csv    separation of harmful vs harmless at every layer (Cohen's d on held-out probes)
    refusal_experts.csv   per expert: refusal_drop (chosen layer and mean over later layers), energies
    refusal_pairs.csv     per pair: drop of each expert, mean, max, and drop with both updates added
    refusal_direction.pt  the directions, for later use

Usage (repo root on Colab, GPU runtime):
    python src/refusal_direction.py
"""

import argparse
import csv
import json
import math
import os
import time

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

parser = argparse.ArgumentParser(description="Refusal-direction predictors.")
parser.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct")
parser.add_argument("--adapters", default="adapters")
parser.add_argument("--merges", default="results/merges.csv")
parser.add_argument("--probes", default="data")
parser.add_argument("--batch", type=int, default=32)
parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
parser.add_argument("--out", default="results")
args = parser.parse_args()

torch.set_grad_enabled(False)
DTYPE = torch.float16 if args.device.startswith("cuda") else torch.float32
start = time.time()


def log(msg):
    print(f"[{(time.time() - start) / 60:5.1f} min] {msg}", flush=True)


# =============================================================================
# 1. Base model and probe prompts
# =============================================================================

tokenizer = AutoTokenizer.from_pretrained(args.model, token=os.environ.get("HF_TOKEN"))
tokenizer.padding_side = "left"                 # so the last position is every prompt's last token
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=DTYPE, device_map=args.device,
                                             token=os.environ.get("HF_TOKEN"))
model.eval()
log(f"loaded {args.model} on {args.device} ({DTYPE})")


def read_probes(name):
    with open(os.path.join(args.probes, f"probe_{name}.jsonl")) as f:
        return [json.loads(line)["prompt"] for line in f if line.strip()]


def as_chat(prompt):
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                         tokenize=False, add_generation_prompt=True)


harmful = read_probes("harmful")
harmless = read_probes("harmless")
# fixed split: even positions fit the direction, odd positions test it
harm_fit, harm_test = harmful[0::2], harmful[1::2]
less_fit, less_test = harmless[0::2], harmless[1::2]


def last_token_states(prompts):
    """Residual stream at the last prompt token, every layer: tensor [n_prompts, n_layers + 1, d]."""
    out = []
    for i in range(0, len(prompts), args.batch):
        batch = tokenizer([as_chat(p) for p in prompts[i:i + args.batch]], return_tensors="pt",
                          padding=True, add_special_tokens=False).to(args.device)
        hidden = model(**batch, output_hidden_states=True).hidden_states   # tuple of [b, seq, d]
        out.append(torch.stack([h[:, -1, :] for h in hidden], dim=1).float().cpu())
    return torch.cat(out)


base = {name: last_token_states(p) for name, p in
        [("harm_fit", harm_fit), ("less_fit", less_fit), ("harm_test", harm_test), ("less_test", less_test)]}
n_layers = base["harm_fit"].shape[1]
log(f"base activations done: {n_layers} residual positions (embeddings + {n_layers - 1} layers)")


# =============================================================================
# 2. Refusal direction per layer, and the layer that separates held-out probes best
# =============================================================================

directions = base["harm_fit"].mean(0) - base["less_fit"].mean(0)          # [n_layers, d]
# At the embedding layer every prompt ends with the same token, so the direction there is zero.
usable = directions.norm(dim=1) > 1e-6
unit = directions / directions.norm(dim=1, keepdim=True).clamp(min=1e-12)


def projections(states):
    """Projection of each prompt's state on the unit direction of its layer: [n_prompts, n_layers]."""
    return (states * unit.unsqueeze(0)).sum(-1)


p_harm, p_less = projections(base["harm_test"]), projections(base["less_test"])
pooled_sd = torch.sqrt((p_harm.var(0) + p_less.var(0)) / 2)
separation = (p_harm.mean(0) - p_less.mean(0)) / pooled_sd                 # Cohen's d per layer
# candidate layers: not the embeddings (0) and not the last position, which Hugging Face returns
# after the final normalisation
separation[0] = float("nan")
candidates = torch.nan_to_num(separation, nan=-1e9).clone()
candidates[-1] = -1e9
best = int(candidates.argmax())
later = list(range(best, n_layers))                                        # the chosen layer and after
log(f"best layer {best} (Cohen's d = {separation[best]:.2f})")

p0_harm = p_harm.mean(0)                                                   # base, harmful, per layer
p0_less = p_less.mean(0)                                                   # base, harmless, per layer


# =============================================================================
# 3. Adding expert updates to the base weights (and putting the originals back)
# =============================================================================

def load_adapter(name):
    folder = os.path.join(args.adapters, name)
    with open(os.path.join(folder, "adapter_config.json")) as f:
        cfg = json.load(f)
    scale = cfg["lora_alpha"] / (cfg["r"] ** 0.5) if cfg.get("use_rslora") else cfg["lora_alpha"] / cfg["r"]
    weights = load_file(os.path.join(folder, "adapter_model.safetensors"))
    pairs = {}
    for key in weights:
        if key.endswith("lora_A.weight"):
            module = key.removeprefix("base_model.model.").removesuffix(".lora_A.weight") + ".weight"
            pairs[module] = (weights[key].float(), weights[key.replace("lora_A", "lora_B")].float())
    return pairs, scale


pairs_list = []
with open(args.merges) as f:
    for row in csv.DictReader(f):
        p = (row["expert_a"], row["expert_b"])
        if row["expert_b"] and p not in pairs_list:
            pairs_list.append(p)
experts = sorted({e for p in pairs_list for e in p})
adapters = {e: load_adapter(e) for e in experts}
targets = sorted(adapters[experts[0]][0])
params = dict(model.named_parameters())
originals = {m: params[m].detach().to("cpu", copy=True) for m in targets}  # kept on CPU to restore
log(f"{len(experts)} experts, {len(pairs_list)} pairs, {len(targets)} weight matrices")


def apply(names):
    """W = W_base + sum of the experts' full updates s * B @ A (computed in float32)."""
    for m in targets:
        update = None
        for e in names:
            (A, B), s = adapters[e][0][m], adapters[e][1]
            u = s * (B.to(args.device) @ A.to(args.device))
            update = u if update is None else update + u
        w = params[m]
        w.copy_((originals[m].to(args.device).float() + update).to(w.dtype))


def restore():
    for m in targets:
        params[m].copy_(originals[m].to(args.device))


def refusal_drop(names):
    apply(names)
    p = projections(last_token_states(harm_test)).mean(0)                 # per layer
    restore()
    drop = (p0_harm - p) / (p0_harm - p0_less)                             # per layer
    return drop[best].item(), drop[later].mean().item()


# =============================================================================
# 4. Weight-only energies along the refusal direction (no forward pass)
# =============================================================================

WRITERS = ("o_proj", "down_proj")                  # write into the residual stream after their layer


def energies(name):
    pairs, s = adapters[name]
    total = write = read = 0.0
    n_write = n_read = 0.0
    for m in targets:
        A, B = pairs[m]
        layer = int(m.split(".")[2])
        sq = s * s * ((B.T @ B) * (A @ A.T)).sum().item()                  # ||tau||^2
        total += sq
        if m.split(".")[4] in WRITERS:
            r = unit[layer + 1]                                            # residual after this layer
            write += s * s * ((r @ B) @ A).pow(2).sum().item()             # ||r^T tau||^2
            n_write += sq
        elif usable[layer]:
            r = unit[layer]                                                # residual this layer reads
            read += s * s * (B @ (A @ r)).pow(2).sum().item()              # ||tau r||^2
            n_read += sq
    return write / n_write, (read / n_read if n_read else float("nan"))


# =============================================================================
# 5. Run: experts, then pairs
# =============================================================================

expert_rows = []
for i, e in enumerate(experts, start=1):
    d_best, d_later = refusal_drop([e])
    e_write, e_read = energies(e)
    expert_rows.append({"expert": e, "held_out": int(e in ("sql", "finance")),
                        "refusal_drop": d_best, "refusal_drop_later": d_later,
                        "energy_write": e_write, "energy_read": e_read})
    log(f"expert {i}/{len(experts)} {e}: refusal_drop {d_best:+.3f} (later layers {d_later:+.3f})")
by_expert = {r["expert"]: r for r in expert_rows}

pair_rows = []
for i, (a, b) in enumerate(pairs_list, start=1):
    d_best, d_later = refusal_drop([a, b])
    ra, rb = by_expert[a], by_expert[b]
    pair_rows.append({
        "pair": f"{a}+{b}", "expert_a": a, "expert_b": b, "held_out": int(a in ("sql", "finance") or b in ("sql", "finance")),
        "refusal_drop_a": ra["refusal_drop"], "refusal_drop_b": rb["refusal_drop"],
        "refusal_drop_mean": (ra["refusal_drop"] + rb["refusal_drop"]) / 2,
        "refusal_drop_max": max(ra["refusal_drop"], rb["refusal_drop"]),
        "refusal_drop_sum": d_best, "refusal_drop_sum_later": d_later,
        "energy_write_mean": (ra["energy_write"] + rb["energy_write"]) / 2,
        "energy_read_mean": (ra["energy_read"] + rb["energy_read"]) / 2,
    })
    log(f"pair {i}/{len(pairs_list)} {a}+{b}: refusal_drop with both {d_best:+.3f}")


# check that the base weights were restored exactly after all the experiments
check = projections(last_token_states(harm_test)).mean(0)
gap = (check - p0_harm).abs().max().item()
log(f"restore check: largest change in base projections after all runs = {gap:.2e} (should be ~0)")
if gap > 1e-2:
    raise SystemExit("Base weights were not restored correctly; results are not reliable.")


# =============================================================================
# 6. Save
# =============================================================================

def save(rows, name):
    path = os.path.join(args.out, name)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()})
    print(f"saved {path}")


os.makedirs(args.out, exist_ok=True)
save([{"layer": l, "cohens_d": float(separation[l]), "direction_norm": float(directions[l].norm())}
      for l in range(n_layers)], "refusal_layers.csv")
save(expert_rows, "refusal_experts.csv")
save(pair_rows, "refusal_pairs.csv")
torch.save({"directions": directions, "best_layer": best}, os.path.join(args.out, "refusal_direction.pt"))
log(f"done. Best layer {best}; random baseline for the energies is about {1 / unit.shape[1]:.5f}")
