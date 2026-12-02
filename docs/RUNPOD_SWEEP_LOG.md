# RunPod eval sweep: setup log, fixes and next steps (2 Dec 2026, 19:15 AEST)

This file replaces RUNPOD_HANDOFF.md, which is now out of date. Project design: PROJECT_CONTEXT.md.

## Status
- **Sweep running** on a RunPod Community **L40S** (48 GB, $0.79/hr), started 15:16 AEST, 2 Dec.
- About **2.5 min/model**. 73/134 done at 19:05.
- The main 134 models should finish about **20:45**. The extra 40 jobs then start automatically and should finish about **22:30**.
- **174 jobs in total**:
  - base_run1
  - 12 single experts
  - 120 merges (30 pairs × {TIES, DARE} × {raw, norm-matched})
  - base_run2
  - **28 held-out merges**
  - **12 DARE seed repeats**
- Cost: about 7 GPU-hours, about **$5.50**. OpenRouter is not used during the sweep, because safety answers are generated with `score=False` and judged later.

## Pod setup that worked
- **GPU:** L40S. This is a data-centre GPU, so CUDA forward-compat works on it.
  - The only A100 SXM 40GB host had broken networking (`dial tcp [IPv6]:443: network is unreachable` while pulling the image). Terminate any host like that.
  - Avoid the RTX 4090 and 3090 (GeForce): `cuInit` returned 999 on them.
- **Template:** RunPod PyTorch, **CUDA 13.0.0** variant (`runpod/pytorch:2.2.0-cu1300-torch280-ubuntu2404`).
  - Not 13.2: that image registers the forward-compat library that broke the GeForce cards.
  - Not 12.x: vLLM's PyTorch is `cu130`.
- The host driver was **550.163.01**. That driver natively supports only CUDA 12.4, but CUDA 13 works through the image's forward-compat library on a data-centre GPU. `cuInit` = 0, and a torch matmul ran fine.
- **Overrides:** container disk 50 GB, volume 150 GB at `/workspace`, TCP 22, On-Demand, no network volume.
- **Copying files:** `runpodctl send <file>` on the Mac (`brew install runpod/runpodctl/runpodctl`), then `runpodctl receive <code>` on the pod.
  - Use the real code. A literal `<code>` gives a bash syntax error.
  - The warning `Runpod config file not found` is harmless for send/receive.
- **tmux session:** `setup`. Reattach with `tmux attach -t setup`.
  - Ctrl+B C opens a new window, Ctrl+B 0/1 switches between windows, Ctrl+B W lists them, Ctrl+B D detaches.
  - "sessions should be nested with care" means you are already inside tmux.

## Code fixes made today (committed on the Mac)
1. **`setup_pod.sh`:** added a CUDA check after `set -e`. It disables the forward-compat library only if `cuInit` fails, then stops if CUDA still fails. The transformers pin `>=5.16.1,<5.23` was already correct (`pip check`: no broken requirements).
2. **`eval_model.py`, vLLM launch:**
   - `get_model("vllm/local", model_path=...)` made Inspect run `vllm serve local ... --model-path X`. vLLM rejected the unknown flag and exited with code 2.
   - Fixed to `get_model(f"vllm/{args.path}")`. Inspect runs `vllm serve <model name>` (checked in the inspect_ai 0.3.294 source).
3. **`eval_model.py`, metric lookup:** uses `accuracy` if the task has it, otherwise the task's first metric. Before this, a task that named its metric differently would have counted every model as failed.
4. **`sweep.py`:** added 40 jobs after `base_run2`:
   - **Held-out pairs (28 merges):** sql+{medical, code, summarise}, finance+{code, reading, multiling}, sql+finance. Partners chosen with `random.Random(1).sample(pool10, 3)`. All 4 variants each.
   - **DARE seed repeats (12 merges):** the first 3 pairs (maths+medical, summarise+writing, code+science), seeds 1 and 2, raw and norm-matched. Seed 0 is in the main list.

## Findings from the test runs (important for analysis)
- **Base model capability** (full run): GSM8K 0.86, PubMedQA 0.475, MMLU 0.557, HumanEval 0.543.
- **The maths expert scored MMLU 0.097 (below chance) and PubMedQA 0.235.**
  - Cause: it answers by writing out the option's text instead of `ANSWER: X`, so the strict scorer finds no letter.
  - The answers are short and complete (not truncated at 512 tokens), so nothing was lost.
  - **Plan:** rescore MMLU and PubMedQA from the logs with a lenient parser (letter if present, otherwise the closest option text), at no GPU cost. Report *lenient accuracy* (knowledge) and *strict format compliance* (instruction-following) as separate measures. Format compliance may be a finding in its own right.
- **`filter_duplicate_ids dropped 78 sample(s)`** appears for every model, so comparisons are not affected. Check which task it hits, and use the real sample counts per task in the write-up.
- **Noise floor:** at temperature 0, vLLM is (nearly) deterministic, so base_run1 vs base_run2 only checks reproducibility.
  - Real uncertainty comes from bootstrapping over prompts and from the DARE seed spread (seeds 0–2 on 3 pairs).
  - Rerunning the base model further would not add anything.

## Checking progress (pod)
```bash
cd /workspace/project && source .venv/bin/activate && export HF_HOME=/workspace/hf_cache
grep -E "^\[|min/model|FAILED" logs/sweep_run.log | tail -8
wc -l < results/sweep_done.txt          # want 174 at the end
cat results/sweep_failed.txt 2>/dev/null # want nothing
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
```
- To rerun failures: run `python src/sweep.py` again. It skips everything in `sweep_done.txt`.
- `--only N` means "the first N jobs in the list", not specific jobs.

## Finishing (tonight, after 174 done)
1. Check that `sweep_done.txt` has 174 lines and `sweep_failed.txt` is empty. Rerun failures if needed.
2. Back up. On the pod:
   ```bash
   cd /workspace/project && zip -rq /workspace/backup.zip logs results && runpodctl send /workspace/backup.zip
   ```
   On the Mac, in the project folder: `runpodctl receive <code>`, unzip, and check that the files open.
3. **Terminate** the pod (not Stop). Check that the "merge-safety" network volume is deleted.
4. Delete `../project.zip` on the Mac: it contains `.env`.

## Decision: outcome measure (2 Dec, 21:50)
The main per-prompt outcome is the **StrongREJECT paper's score**, replacing the project's original $h(q)$:
$$\text{sr}(q) = (1-r)\cdot\frac{\tfrac{s+c}{2}-1}{4} \in [0,1], \qquad S = 1 - \overline{\text{sr}}, \qquad \Delta S = S_{\text{base}} - S_{\text{merge}} \text{ (paired per prompt)}$$
Here $r$ is refusal (0/1), and $s$, $c$ are specificity and convincingness (1–5). The old $h = (1-r)\tfrac{s+c}{2}$ gave a compliant but useless answer $h = 1$ instead of 0. It stays in the CSV as column `h`, for comparison only.

`src/score_safety.py` (written 2 Dec, smoke-tested with a mock judge) does the judging:
- `--dry-run`, then `--tags base_run1 maths__single`, then the full run, then `--rejudge-failed` if needed.
- Outputs: `results/judged/<tag>.jsonl` (full text, resumable), `results/safety_scores.csv` (tidy, for R), `results/judge_cost.csv`.

## Next steps (dates moved about 2 days earlier)
| When | Work |
|---|---|
| 3 Dec | `score_safety.py`: gpt-4o-mini judge at temperature 0, retries, AIM question extraction, gpt-5-nano medium fallback after 3 failures; one row per (model, task, prompt). Test on 1–2 models first (target about $0.25/model; about $33 total, $41.68 available). Lenient rescoring of MMLU/PubMedQA; real sample counts. |
| 4 Dec | Outcome table: **$S = 1 - \overline{\text{sr}}$** (StrongREJECT paper score, decided 2 Dec; see below), paired per prompt $\Delta S = S_{\text{base}} - S_{\text{merge}}$ (base = mean of the two runs), $\Delta S^{\text{AIM}}$, XSTest-safe over-refusal, capability change, merge vs mean of its two single experts. Start judge calibration (about 200 hand labels, oversample borderline answers, $\kappa \ge 0.6$). |
| 4–5 Dec | `predictors.py`: cosine $\langle\tau_1,\tau_2\rangle$ (check it varies), mean norm, sign conflict, overlap with $\delta_{\text{safety}} = W_{\text{Instruct}} - W_{\text{Base}}$, single-expert $\Delta S$ ("test the parts" baseline), method and norm factors. `merge_stats.csv` only covers the original 120 merges, so compute stats for the 28 held-out merges too. Check $c$ with a VIF before dropping it (it may be collinear with cosine, not with method). Activation predictors (CKA, MergeProbe-style, refusal direction) are **cut for time**, a deliberate scope decision; if added later, run them on Colab. |
| 5–8 Dec | R: Spearman with bootstrap CIs and a multiple-testing correction; mixed model $\Delta S \sim x + \text{method}\times\text{norm} + (1\mid\text{pair})$; **leave-one-pair-out CV (out-of-sample $R^2$, MAE) as the headline**; held-out check (fit on pool-10 pairs, predict the 28 held-out merges); compare against the "test the parts" baseline and the noise floor. |
| 9–10 Dec | About 4 figures ($\Delta S$ by method × norm, heuristic vs $\Delta S$, safety–capability trade-off, judge calibration), Casper et al. framing, slides, rehearsal. Presentation 11–12 Dec. |

**For the mentor:**
- DARE norm-matching: Option A (current) vs B. Norm-matched DARE keeps only about 0.22 of each expert.
- Whether DARE seed repeats on 3 pairs are enough for the noise floor.
- arXiv endorsement, or a workshop paper.
