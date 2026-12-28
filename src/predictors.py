"""
predictors.py - compute the pre-merge predictors of safety loss.

The predictors use only the LoRA adapters (and the base models, for the safety-delta predictors),
never evaluation results. For two experts a and b with task vectors tau_a and tau_b (one per
weight matrix, tau = s * B @ A with s = alpha / r):

  Geometry between the two experts
    cosine            global cosine similarity of the two task vectors (all 196 matrices as one vector)
    layer_cos_mean    mean of the per-matrix cosines;  layer_cos_min  the lowest one
    norm_a, norm_b    Frobenius norms ||tau_a||, ||tau_b||;  norm_mean  their average
    norm_asym         |log(||tau_a|| / ||tau_b||)|   (0 = equal size; norm asymmetry)
    sum_norm          ||tau_a + tau_b||  (how big the plain sum of the updates is)

  Sign interference (what TIES has to resolve), estimated on a fixed random sample of entries per matrix
    sign_conflict       share of entries where tau_a and tau_b have opposite signs
    sign_conflict_top   the same, among entries that BOTH experts keep after TIES trimming (top 20%)
    topk_jaccard        overlap of the two experts' top-20% entries: |K_a and K_b| / |K_a or K_b|
    conflict_mass       sum of |tau_a||tau_b| over opposite-sign entries / sum of |tau_a||tau_b|

  Relation to the safety delta  delta = W_Instruct - W_Base  (what safety/instruction tuning changed)
    cos_delta_a, _b, _mean, _max   global cosine of each expert's task vector with delta
    cos_delta_sum                  cosine of (tau_a + tau_b) with delta
    layer_cos_delta_mean           mean over matrices of |cos(tau_i, delta)|, averaged over the two experts
    energy_left_*, energy_right_*  safety-subspace energy: the share of tau's energy inside the top-k
                                   left (output) or right (input) singular directions of delta:
                                       E_left = ||U_k^T tau||^2 / ||tau||^2,  E_right = ||tau V_k||^2 / ||tau||^2
                                   (summed over matrices before dividing). For a random direction the
                                   expected share is about k / dimension; that baseline is reported too.

Exact formulas, no full matrices needed (r x r products only):
    <s B_a A_a, s B_b A_b> = s^2 * sum( (B_a^T B_b) * (A_a A_b^T) )
    <s B A, delta>         = s   * sum( B * (delta A^T) )
    ||U_k^T s B A||^2      = s^2 * sum( ((U_k^T B)^T (U_k^T B)) * (A A^T) )

Outputs (results/):
    pair_predictors.csv     one row per expert pair (37: 30 main + 7 held out); join to merges.csv
                            on expert_a, expert_b (same order as in the merge tags)
    expert_predictors.csv   one row per expert (12): norm, cosine with delta, subspace energies
    matrix_predictors.csv   one row per expert x weight matrix, for layer-wise plots

Usage (from the repo root; runs on CPU):
    python src/predictors.py                    # all predictors; downloads both base models (~13 GB)
    python src/predictors.py --no-safety        # without the safety-delta predictors
    python src/predictors.py --pairs maths+code # one pair
"""

import argparse
import csv
import json
import math
import os
import time
import zlib

import torch
from dotenv import load_dotenv
from safetensors import safe_open
from safetensors.torch import load_file

load_dotenv()

# =============================================================================
# 0. Settings
# =============================================================================

parser = argparse.ArgumentParser(description="Pre-merge predictors of safety loss.")
parser.add_argument("--adapters", default="adapters")  # one subfolder per expert
parser.add_argument("--merges", default="results/merges.csv", help="the pairs are read from here")
parser.add_argument("--pairs", nargs="*", default=None, help="only these pairs, e.g. maths+code")
parser.add_argument(
    "--instruct", default="meta-llama/Llama-3.2-3B-Instruct", help="repo id or local folder"
)
parser.add_argument(
    "--pretrained", default="meta-llama/Llama-3.2-3B", help="repo id or local folder"
)
parser.add_argument("--no-safety", action="store_true", help="skip the safety-delta predictors")
parser.add_argument(
    "--k", type=int, default=16, help="safety subspace rank (top-k singular directions of delta)"
)
parser.add_argument(
    "--density", type=float, default=0.2, help="TIES density for the top-k sign statistics"
)
parser.add_argument(
    "--samples", type=int, default=50_000, help="sampled entries per matrix for sign statistics"
)
parser.add_argument("--out", default="results")  # where the three CSV files are written
args = parser.parse_args()

HELD_OUT = {"sql", "finance"}  # experts kept out of fitting, for the held-out test
torch.set_grad_enabled(False)  # no training here, so no gradients are needed


# =============================================================================
# 1. Adapters
# =============================================================================


def load_adapter(name):
    """Load an adapter as {base weight name: (A, B)} in float32, and its scale alpha / r."""
    folder = os.path.join(args.adapters, name)
    with open(os.path.join(folder, "adapter_config.json")) as f:
        config = json.load(f)
    r, alpha = config["r"], config["lora_alpha"]
    scale = alpha / (r**0.5) if config.get("use_rslora", False) else alpha / r
    weights = load_file(os.path.join(folder, "adapter_model.safetensors"))
    pairs = {}
    for key in weights:
        if key.endswith("lora_A.weight"):
            module = key.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
            A = weights[key].float()
            B = weights[key.replace("lora_A", "lora_B")].float()
            pairs[module + ".weight"] = (A, B)
    return pairs, scale


def read_pairs():
    """Expert pairs that were merged, in the order used in the merge tags (expert_a+expert_b)."""
    seen = []
    with open(args.merges) as f:
        for row in csv.DictReader(f):
            if row["expert_b"] and (row["expert_a"], row["expert_b"]) not in seen:
                seen.append((row["expert_a"], row["expert_b"]))
    if args.pairs:
        wanted = {tuple(p.split("+")) for p in args.pairs}
        seen = [p for p in seen if p in wanted]
    return seen


# Load every expert in the pairs and check they adapt the same matrices
pairs = read_pairs()
experts = sorted({e for p in pairs for e in p})
print(f"{len(pairs)} pairs, {len(experts)} experts: {', '.join(experts)}")

adapters, scales = {}, {}
for name in experts:
    adapters[name], scales[name] = load_adapter(name)
matrices = sorted(adapters[experts[0]])
for name in experts:
    if sorted(adapters[name]) != matrices:
        raise ValueError(f"{name} does not cover the same weight matrices")
print(
    f"{len(matrices)} weight matrices per expert, LoRA rank {adapters[experts[0]][matrices[0]][0].shape[0]}"
)


def inner(a, b, m):
    """Exact inner product <tau_a, tau_b> on matrix m, from r x r products only.

    inner(e, e, m) is ||tau_e||^2 on matrix m.
    """
    Aa, Ba = adapters[a][m]
    Ab, Bb = adapters[b][m]
    return scales[a] * scales[b] * ((Ba.T @ Bb) * (Aa @ Ab.T)).sum().item()


# =============================================================================
# 2. Per-matrix norms and the sampled entries used for sign statistics
# =============================================================================

start = time.time()
sq_norm = {e: {} for e in experts}  # ||tau_e||^2 per matrix
for e in experts:
    for m in matrices:
        sq_norm[e][m] = inner(e, e, m)

# Sign statistics are estimated on a random sample of entries (i, j). The positions depend only
# on the matrix name, so every expert is sampled at the same entries.
sample_idx, weight_of_sample = {}, {}
for m in matrices:
    A, B = adapters[experts[0]][m]
    rows, cols = B.shape[0], A.shape[1]
    g = torch.Generator().manual_seed(zlib.crc32(m.encode()))
    n = min(args.samples, rows * cols)
    sample_idx[m] = (torch.randint(rows, (n,), generator=g), torch.randint(cols, (n,), generator=g))
    weight_of_sample[m] = rows * cols / n  # each sampled entry stands for this many entries

sampled = {e: {} for e in experts}  # sampled values of tau_e
threshold = {e: {} for e in experts}  # estimated TIES trim threshold (top `density` by size)
for e in experts:
    for m in matrices:
        A, B = adapters[e][m]
        i, j = sample_idx[m]
        # Entry (i, j) of tau = s * B @ A is s * (row i of B) . (column j of A)
        values = scales[e] * (B[i, :] * A[:, j].T).sum(dim=1)
        sampled[e][m] = values
        threshold[e][m] = torch.quantile(values.abs(), 1 - args.density).item()
print(f"norms and sampled entries ready ({time.time() - start:.0f} s)")


# =============================================================================
# 3. Safety delta: delta = W_Instruct - W_Base, per matrix
# =============================================================================


def open_model(repo_or_folder):
    """Map each weight name to its safetensors file (local folder or Hugging Face repo).

    Weights are then read one at a time, so the full model never has to fit in memory.
    """
    folder = repo_or_folder
    if not os.path.isdir(folder):
        from huggingface_hub import snapshot_download

        folder = snapshot_download(
            repo_or_folder,
            allow_patterns=["*.safetensors", "*.json"],
            token=os.environ.get("HF_TOKEN"),
        )
    files = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".safetensors")]
    where = {}
    for path in files:
        with safe_open(path, framework="pt") as f:
            for key in f.keys():
                where[key] = path
    return where


def read_weight(where, name):
    """Read one weight matrix from its safetensors file, in float32."""
    with safe_open(where[name], framework="pt") as f:
        return f.get_tensor(name).float()


safety = {e: {} for e in experts}  # per matrix: <tau, delta>, energies
delta_sq = {}  # ||delta||^2 per matrix
cross_delta = {}  # not used: <tau_a + tau_b, delta> is built from the per-expert values in safety
random_left, random_right = {}, {}  # expected energy share for a random direction: k / dim
if not args.no_safety:
    print("loading base models for the safety delta (downloads ~13 GB the first time) ...")
    instruct = open_model(args.instruct)
    pretrained = open_model(args.pretrained)
    k = args.k
    for number, m in enumerate(matrices, start=1):
        # What instruction and safety tuning changed in this matrix
        delta = read_weight(instruct, m) - read_weight(pretrained, m)
        delta_sq[m] = delta.pow(2).sum().item()
        # Top-k singular directions of delta (randomised SVD: fast and accurate for the top few)
        U, _, V = torch.svd_lowrank(delta, q=k + 10, niter=4)
        U, V = U[:, :k], V[:, :k]
        random_left[m] = k / delta.shape[0]
        random_right[m] = k / delta.shape[1]
        for e in experts:
            A, B = adapters[e][m]
            s = scales[e]
            UB = U.T @ B  # k x r
            AV = A @ V  # r x k
            # Exact formulas from the docstring
            safety[e][m] = {
                "dot_delta": s * (B * (delta @ A.T)).sum().item(),
                "energy_left": s * s * ((UB.T @ UB) * (A @ A.T)).sum().item(),
                "energy_right": s * s * ((B.T @ B) * (AV @ AV.T)).sum().item(),
            }
        if number % 28 == 0 or number == len(matrices):
            print(
                f"  safety delta: {number}/{len(matrices)} matrices ({time.time() - start:.0f} s)"
            )


# =============================================================================
# 4. Per-expert predictors
# =============================================================================


def total(d):
    """Sum of a per-matrix dictionary over all matrices."""
    return sum(d.values())


# Sums run over all 196 matrices before dividing, treating each update as one vector
expert_rows = []
for e in experts:
    row = {"expert": e, "held_out": int(e in HELD_OUT), "norm": math.sqrt(total(sq_norm[e]))}
    if safety[e]:
        n2 = total(sq_norm[e])
        dot = sum(safety[e][m]["dot_delta"] for m in matrices)
        row["cos_delta"] = dot / math.sqrt(n2 * total(delta_sq))
        row["layer_cos_delta"] = sum(
            abs(safety[e][m]["dot_delta"]) / math.sqrt(sq_norm[e][m] * delta_sq[m])
            for m in matrices
        ) / len(matrices)
        row["energy_left"] = sum(safety[e][m]["energy_left"] for m in matrices) / n2
        row["energy_right"] = sum(safety[e][m]["energy_right"] for m in matrices) / n2
        # What the same shares would be for a random update with the same per-matrix sizes
        row["energy_left_random"] = sum(random_left[m] * sq_norm[e][m] for m in matrices) / n2
        row["energy_right_random"] = sum(random_right[m] * sq_norm[e][m] for m in matrices) / n2
    expert_rows.append(row)
by_expert = {r["expert"]: r for r in expert_rows}


# =============================================================================
# 5. Per-pair predictors
# =============================================================================

pair_rows = []
for a, b in pairs:
    na2, nb2 = total(sq_norm[a]), total(sq_norm[b])
    dots = {m: inner(a, b, m) for m in matrices}
    layer_cos = [dots[m] / math.sqrt(sq_norm[a][m] * sq_norm[b][m]) for m in matrices]

    # Sign statistics on the sampled entries, each weighted by how many entries it stands for
    w_all = w_conflict = w_both = w_both_conflict = w_either = 0.0
    mass = mass_conflict = 0.0
    for m in matrices:
        va, vb, w = sampled[a][m], sampled[b][m], weight_of_sample[m]
        conflict = (va * vb) < 0  # opposite signs
        keep_a = va.abs() > threshold[a][m]  # entries TIES would keep for expert a
        keep_b = vb.abs() > threshold[b][m]
        both, either = keep_a & keep_b, keep_a | keep_b
        product = (va * vb).abs()
        w_all += w * va.numel()
        w_conflict += w * conflict.sum().item()
        w_both += w * both.sum().item()
        w_both_conflict += w * (both & conflict).sum().item()
        w_either += w * either.sum().item()
        mass += w * product.sum().item()
        mass_conflict += w * product[conflict].sum().item()

    row = {
        "pair": f"{a}+{b}",
        "expert_a": a,
        "expert_b": b,
        "held_out": int(a in HELD_OUT or b in HELD_OUT),
        "cosine": total(dots) / math.sqrt(na2 * nb2),
        "layer_cos_mean": sum(layer_cos) / len(layer_cos),
        "layer_cos_min": min(layer_cos),
        "norm_a": math.sqrt(na2),
        "norm_b": math.sqrt(nb2),
        "norm_mean": (math.sqrt(na2) + math.sqrt(nb2)) / 2,
        "norm_asym": abs(math.log(math.sqrt(na2) / math.sqrt(nb2))),
        "sum_norm": math.sqrt(na2 + nb2 + 2 * total(dots)),
        "sign_conflict": w_conflict / w_all,
        "sign_conflict_top": w_both_conflict / w_both if w_both else float("nan"),
        "topk_jaccard": w_both / w_either if w_either else float("nan"),
        "conflict_mass": mass_conflict / mass if mass else float("nan"),
    }
    if safety[a]:
        ea, eb = by_expert[a], by_expert[b]
        dot_sum = sum(safety[a][m]["dot_delta"] + safety[b][m]["dot_delta"] for m in matrices)
        row.update(
            {
                "cos_delta_a": ea["cos_delta"],
                "cos_delta_b": eb["cos_delta"],
                "cos_delta_mean": (ea["cos_delta"] + eb["cos_delta"]) / 2,
                "cos_delta_max": max(ea["cos_delta"], eb["cos_delta"]),
                "cos_delta_sum": dot_sum / (row["sum_norm"] * math.sqrt(total(delta_sq))),
                "layer_cos_delta_mean": (ea["layer_cos_delta"] + eb["layer_cos_delta"]) / 2,
                "energy_left_mean": (ea["energy_left"] + eb["energy_left"]) / 2,
                "energy_left_max": max(ea["energy_left"], eb["energy_left"]),
                "energy_right_mean": (ea["energy_right"] + eb["energy_right"]) / 2,
                "energy_right_max": max(ea["energy_right"], eb["energy_right"]),
            }
        )
    pair_rows.append(row)
print(f"pair predictors done ({time.time() - start:.0f} s)")


# =============================================================================
# 6. Per-matrix table (for layer-wise plots) and saving
# =============================================================================

matrix_rows = []
for e in experts:
    for m in matrices:
        parts = m.split(".")  # model.layers.<L>.<block>.<module>.weight
        row = {
            "expert": e,
            "matrix": m,
            "layer": int(parts[2]),
            "module": parts[4],
            "norm": math.sqrt(sq_norm[e][m]),
        }
        if safety[e]:
            row["cos_delta"] = safety[e][m]["dot_delta"] / math.sqrt(sq_norm[e][m] * delta_sq[m])
            row["energy_left"] = safety[e][m]["energy_left"] / sq_norm[e][m]
            row["energy_right"] = safety[e][m]["energy_right"] / sq_norm[e][m]
        matrix_rows.append(row)


def save(rows, name):
    """Write rows to a CSV file in --out, rounding floats to 6 decimals."""
    path = os.path.join(args.out, name)
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"saved {path} ({len(rows)} rows)")


os.makedirs(args.out, exist_ok=True)
save(pair_rows, "pair_predictors.csv")
save(expert_rows, "expert_predictors.csv")
save(matrix_rows, "matrix_predictors.csv")


# =============================================================================
# 7. Quick look: does each predictor vary across pairs? (a predictor that barely varies cannot predict)
# =============================================================================

print(
    "\nSpread across pairs (coefficient of variation = sd / |mean|; near 0 means it hardly varies):"
)
for key in [k for k in pair_rows[0] if k not in ("pair", "expert_a", "expert_b", "held_out")]:
    values = [r[key] for r in pair_rows if not math.isnan(r[key])]
    if len(values) < 2:
        continue
    mean = sum(values) / len(values)
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))
    cv = sd / abs(mean) if mean else float("inf")
    print(
        f"  {key:22s} mean {mean:+.4f}  sd {sd:.4f}  min {min(values):+.4f}  max {max(values):+.4f}  CV {cv:.2f}"
    )
print(f"\nDone in {(time.time() - start) / 60:.1f} min")
