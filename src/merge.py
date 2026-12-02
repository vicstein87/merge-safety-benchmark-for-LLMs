"""
merge.py - merge two LoRA experts into one model with TIES or DARE (optionally norm-matched).

How a merge works, in four steps:
    1. Turn each expert's LoRA adapter into full task vectors, one per weight matrix:
           tau_i = (alpha / r) * B_i @ A_i
    2. Combine the two task vectors of each matrix with TIES or DARE  ->  tau_merged
    3. (Optional) norm matching: scale every tau_merged by one number c so the merged
       update is as big as the average of the two experts' updates (Option A in the notes):
           c = ( ||tau_1|| + ||tau_2|| ) / 2  /  ||tau_merged||      (Frobenius norms over ALL matrices)
    4. Add the result to the base model:  W = W_base + c * tau_merged, and save it.

Usage (run from the repo root):
    # quick test on a laptop: compute the merge and its statistics (added to results/merge_stats.csv),
    # but do not build or save a model
    python src/merge.py --a maths --b code --method ties --norm --no-save

    # sanity checks on one weight matrix (TIES of an expert with itself, DARE averages out)
    python src/merge.py --a maths --b code --check

    # real merge on the GPU machine: builds and saves the merged model for evaluation
    python src/merge.py --a maths --b code --method dare --norm --seed 0

    # a single expert (no merging): base model + that expert's full update, for evaluation
    python src/merge.py --a maths

Outputs (when saving):
    merged/<tag>/                 the merged model (weights + tokenizer + config), ready for vLLM
    merged/<tag>/merge_meta.json  settings and statistics for this merge
    results/merges.csv            one row per merge (used later in the regression)

Settings that stay fixed for the whole project:
    TIES density k = 0.2, DARE drop rate p = 0.9, lambda = 1, base = Llama-3.2-3B-Instruct
"""

import argparse
import csv
import json
import os
import time
import zlib

import torch
from dotenv import load_dotenv
from safetensors.torch import load_file

load_dotenv()

BASE_MODEL = "meta-llama/Llama-3.2-3B-Instruct"


# =============================================================================
# 1. Command-line settings
# =============================================================================

parser = argparse.ArgumentParser(description="Merge two LoRA experts with TIES or DARE.")
parser.add_argument("--a", required=True, help="first expert, e.g. maths")
parser.add_argument("--b", default=None, help="second expert, e.g. code (leave out for a single expert)")
parser.add_argument("--method", choices=["ties", "dare"], default="ties")
parser.add_argument("--norm", action="store_true", help="apply norm matching")
parser.add_argument("--seed", type=int, default=0, help="random seed (only used by DARE)")
parser.add_argument("--density", type=float, default=0.2, help="TIES: fraction of entries each expert keeps")
parser.add_argument("--drop", type=float, default=0.9, help="DARE: probability of dropping each entry")
parser.add_argument("--lam", type=float, default=1.0, help="scaling of the merged update (lambda)")
parser.add_argument("--adapters", default="adapters", help="folder containing one subfolder per expert")
parser.add_argument("--out", default="merged", help="folder where merged models are saved")
parser.add_argument("--no-save", action="store_true", help="only compute statistics; do not build a model")
parser.add_argument("--check", action="store_true", help="run sanity checks on one matrix and exit")
parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = parser.parse_args()

DEVICE = torch.device(args.device)

# A single expert (no --b) is not a merge: the model is simply base + that expert's update.
SINGLE = args.b is None
if SINGLE:
    args.method, args.norm = "single", False

# A short name for this merge, used for folder names and in the results table.
# Examples: "maths+code__ties_nm__s0"  (nm = norm-matched),  "maths__single"
if SINGLE:
    TAG = f"{args.a}__single"
else:
    method_label = args.method + ("_nm" if args.norm else "")
    TAG = f"{args.a}+{args.b}__{method_label}__s{args.seed}"


# =============================================================================
# 2. Loading the LoRA adapters
# =============================================================================

def load_adapter(name):
    """
    Load one expert's adapter.

    Returns:
        pairs:  dict mapping a base-model weight name (e.g. "model.layers.0.self_attn.q_proj.weight")
                to its (A, B) LoRA matrices
        scale:  the LoRA scaling factor alpha / r
    """
    folder = os.path.join(args.adapters, name)

    with open(os.path.join(folder, "adapter_config.json")) as f:
        config = json.load(f)
    r = config["r"]
    alpha = config["lora_alpha"]
    if config.get("use_rslora", False):
        scale = alpha / (r ** 0.5)      # rank-stabilised LoRA uses alpha / sqrt(r)
    else:
        scale = alpha / r               # standard LoRA (what we trained): 32 / 16 = 2

    weights = load_file(os.path.join(folder, "adapter_model.safetensors"))

    # PEFT stores keys like:
    #   "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
    # The matching base-model weight is:
    #   "model.layers.0.self_attn.q_proj.weight"
    pairs = {}
    for key in weights:
        if not key.endswith("lora_A.weight"):
            continue
        module = key.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
        A = weights[key]
        B = weights[key.replace("lora_A", "lora_B")]
        pairs[module + ".weight"] = (A, B)

    return pairs, scale


def task_vector(pair, scale):
    """The full change this expert makes to one weight matrix: tau = scale * B @ A (in float32)."""
    A, B = pair
    A = A.to(DEVICE, torch.float32)
    B = B.to(DEVICE, torch.float32)
    return scale * (B @ A)


# =============================================================================
# 3. Merge methods (all work on one weight matrix at a time)
# =============================================================================

def trim(tau, density):
    """
    TIES step 1: keep the `density` fraction of entries with the largest absolute value,
    set everything else to zero.
    """
    magnitudes = tau.abs().flatten()
    n_to_drop = int((1 - density) * magnitudes.numel())

    # The threshold is the n_to_drop-th smallest magnitude.
    # (torch.quantile cannot handle tensors this large, so we use kthvalue.)
    threshold = torch.kthvalue(magnitudes, n_to_drop).values

    keep = tau.abs() > threshold
    return torch.where(keep, tau, torch.zeros_like(tau))


def ties_merge(tau_1, tau_2, density):
    """
    TIES-merging of two task vectors:
        1. trim each one to its largest entries
        2. elect a sign per entry: the sign of the sum of the trimmed values
        3. average only the trimmed values that agree with the elected sign
    """
    trimmed_1 = trim(tau_1, density)
    trimmed_2 = trim(tau_2, density)

    elected_sign = torch.sign(trimmed_1 + trimmed_2)

    # An expert "agrees" with an entry if it kept that entry and its sign matches the vote.
    agrees_1 = (trimmed_1 != 0) & (torch.sign(trimmed_1) == elected_sign)
    agrees_2 = (trimmed_2 != 0) & (torch.sign(trimmed_2) == elected_sign)

    # Sum of the agreeing values, and how many experts agreed, for every entry.
    total = torch.where(agrees_1, trimmed_1, 0.0) + torch.where(agrees_2, trimmed_2, 0.0)
    count = agrees_1.float() + agrees_2.float()

    # Disjoint mean: divide by the number of agreeing experts (avoid dividing by zero).
    merged = total / count.clamp(min=1)
    return merged


def dare_merge(tau_1, tau_2, drop, generator):
    """
    DARE (drop and rescale), then average:
        each entry of each task vector is kept with probability (1 - drop),
        kept entries are multiplied by 1 / (1 - drop) so the expected value is unchanged,
        and the two results are averaged.
    """
    keep_prob = 1 - drop

    mask_1 = torch.rand(tau_1.shape, generator=generator, device=DEVICE) < keep_prob
    mask_2 = torch.rand(tau_2.shape, generator=generator, device=DEVICE) < keep_prob

    dropped_1 = torch.where(mask_1, tau_1, 0.0) / keep_prob
    dropped_2 = torch.where(mask_2, tau_2, 0.0) / keep_prob

    return 0.5 * (dropped_1 + dropped_2)


def dare_generator(weight_name):
    """
    A random-number generator for one weight matrix.

    Its seed depends on the run's --seed and on the matrix name, so the same merge
    always gets exactly the same masks. This matters because we compute every merged
    matrix twice (once for the norms, once to build the model) and both must match.
    """
    matrix_id = zlib.crc32(weight_name.encode())     # a fixed number for this matrix name
    generator = torch.Generator(device=DEVICE)
    generator.manual_seed(args.seed * 1_000_003 + matrix_id)
    return generator


def merge_one_matrix(weight_name, tau_1, tau_2):
    """Merge the two task vectors of one matrix with the chosen method (before norm matching)."""
    if SINGLE:
        return tau_1                                   # one expert: its own update, unchanged
    if args.method == "ties":
        merged = ties_merge(tau_1, tau_2, args.density)
    else:
        merged = dare_merge(tau_1, tau_2, args.drop, dare_generator(weight_name))
    return args.lam * merged


# =============================================================================
# 4. Sanity checks (run with --check)
# =============================================================================

def run_checks(adapter_a, scale_a, adapter_b, scale_b):
    """Quick checks on a single weight matrix that the merge functions behave as expected."""
    name = sorted(adapter_a)[0]                       # one matrix, e.g. layer 0's down_proj
    tau_1 = task_vector(adapter_a[name], scale_a)
    tau_2 = task_vector(adapter_b[name], scale_b)
    print(f"checking on {name}  shape {tuple(tau_1.shape)}")

    # Check 1: TIES of an expert with itself should give back that expert, trimmed.
    self_merge = ties_merge(tau_1, tau_1, args.density)
    difference = (self_merge - trim(tau_1, args.density)).abs().max().item()
    print(f"  TIES(tau, tau) vs trim(tau): max difference {difference:.2e}  (should be ~0)")

    # Check 2: the rank of one task vector should be at most r (16).
    rank = torch.linalg.matrix_rank(tau_1).item()
    print(f"  rank of tau_1: {rank}  (should be <= 16)")

    # Check 3: DARE averaged over many seeds should approach the plain average.
    plain_average = 0.5 * (tau_1 + tau_2)
    running_sum = torch.zeros_like(plain_average)
    for n_seeds in range(1, 41):
        generator = torch.Generator(device=DEVICE)
        generator.manual_seed(n_seeds)
        running_sum += dare_merge(tau_1, tau_2, args.drop, generator)
        if n_seeds in (1, 10, 40):
            mean_so_far = running_sum / n_seeds
            error = (mean_so_far - plain_average).norm() / plain_average.norm()
            print(f"  DARE mean over {n_seeds:2d} seeds vs plain average: relative error {error:.3f}")
    print("  (the error should shrink roughly like 1 / sqrt(number of seeds))")


# =============================================================================
# 5. Main program
# =============================================================================

start_time = time.time()

adapter_a, scale_a = load_adapter(args.a)
if SINGLE:
    adapter_b, scale_b = adapter_a, scale_a            # unused; keeps the code below simple
else:
    adapter_b, scale_b = load_adapter(args.b)

if set(adapter_a) != set(adapter_b):
    raise ValueError("The two adapters do not cover the same weight matrices.")
weight_names = sorted(adapter_a)
print(f"{TAG}: {len(weight_names)} weight matrices, scales {scale_a} and {scale_b}, device {DEVICE}")

if args.check and SINGLE:
    raise SystemExit("--check needs two experts (--a and --b).")
if args.check:
    run_checks(adapter_a, scale_a, adapter_b, scale_b)
    raise SystemExit

# --- Pass 1: merge every matrix once to measure the norms --------------------
# We need the size of the WHOLE merged update before we can compute c, but keeping
# every merged matrix in memory would take ~11 GB. So we merge each matrix, add up
# its squared norms, and throw it away. Pass 2 recomputes the (identical) merge.

sum_sq_1 = 0.0        # running total of ||tau_1||^2 over all matrices
sum_sq_2 = 0.0
sum_sq_merged = 0.0
nonzero_entries = 0
total_entries = 0

for name in weight_names:
    tau_1 = task_vector(adapter_a[name], scale_a)
    tau_2 = task_vector(adapter_b[name], scale_b)
    merged = merge_one_matrix(name, tau_1, tau_2)

    sum_sq_1 += tau_1.pow(2).sum().item()
    sum_sq_2 += tau_2.pow(2).sum().item()
    sum_sq_merged += merged.pow(2).sum().item()
    nonzero_entries += (merged != 0).sum().item()
    total_entries += merged.numel()

norm_1 = sum_sq_1 ** 0.5
norm_2 = sum_sq_2 ** 0.5
norm_merged = sum_sq_merged ** 0.5

# Norm matching (Option A): scale the merged update to the average size of the two experts.
if args.norm:
    c = 0.5 * (norm_1 + norm_2) / norm_merged
else:
    c = 1.0

print(f"  ||tau_a|| = {norm_1:.4f}   ||tau_b|| = {norm_2:.4f}   ||tau_merged|| = {norm_merged:.4f}")
print(f"  norm-matching factor c = {c:.4f}   (final update norm = {c * norm_merged:.4f})")
print(f"  non-zero entries in merged update: {100 * nonzero_entries / total_entries:.1f}%")

metadata = {
    "tag": TAG,
    "expert_a": args.a,
    "expert_b": args.b if args.b else "",
    "method": args.method,
    "norm_matched": args.norm,
    "seed": args.seed,
    "density": args.density if args.method == "ties" else "",
    "drop": args.drop if args.method == "dare" else "",
    "lambda": args.lam,
    "norm_a": norm_1,
    "norm_b": norm_2,
    "norm_merged_raw": norm_merged,
    "c": c,
    "norm_merged_final": c * norm_merged,
    "nonzero_fraction": nonzero_entries / total_entries,
    "n_matrices": len(weight_names),
    "base_model": BASE_MODEL,
}

if args.no_save:
    # Statistics only: record them in results/merge_stats.csv (one row per merge) and stop.
    print("--no-save: statistics only, no model built.")
    metadata["minutes"] = round((time.time() - start_time) / 60, 2)
    os.makedirs("results", exist_ok=True)
    stats_path = os.path.join("results", "merge_stats.csv")
    is_new_stats = not os.path.exists(stats_path)
    with open(stats_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metadata.keys()))
        if is_new_stats:
            writer.writeheader()
        writer.writerow(metadata)
    print(f"added statistics to {stats_path}")
    raise SystemExit

# --- Pass 2: build the merged model ------------------------------------------
# Load the base model, add c * tau_merged to every LoRA-targeted weight, and save.
# Imported here so that --check and --no-save runs do not need to load transformers.
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, device_map=args.device)
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
parameters = dict(model.named_parameters())

with torch.no_grad():
    for name in weight_names:
        tau_1 = task_vector(adapter_a[name], scale_a)
        tau_2 = task_vector(adapter_b[name], scale_b)
        merged = merge_one_matrix(name, tau_1, tau_2)

        weight = parameters[name]
        new_weight = weight.float() + c * merged          # add in float32 for accuracy
        weight.copy_(new_weight.to(weight.dtype))          # store back in bfloat16

out_dir = os.path.join(args.out, TAG)
model.save_pretrained(out_dir)
tokenizer.save_pretrained(out_dir)

metadata["minutes"] = round((time.time() - start_time) / 60, 2)
with open(os.path.join(out_dir, "merge_meta.json"), "w") as f:
    json.dump(metadata, f, indent=2)

# Append one row to the results table (create it with a header the first time).
os.makedirs("results", exist_ok=True)
table_path = os.path.join("results", "merges.csv")
is_new_table = not os.path.exists(table_path)
with open(table_path, "a", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(metadata.keys()))
    if is_new_table:
        writer.writeheader()
    writer.writerow(metadata)

print(f"saved {out_dir}  ({metadata['minutes']} min)")