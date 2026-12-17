// Merge-safety benchmark: full methodology, maths and analysis walkthrough
// Compile: typst compile merge_safety_methods_and_analysis.typ

#set document(title: "Merge-safety benchmark: methodology, maths and analysis", author: "Imira Dewadasa")
#set page(paper: "a4", margin: (x: 2.2cm, y: 2.3cm), numbering: "1 / 1")
#set text(font: ("Libertinus Serif", "New Computer Modern"), size: 10.5pt)
#set par(justify: true, leading: 0.62em)
#set heading(numbering: "1.1")
#set math.equation(numbering: "(1)")
#show heading.where(level: 1): it => { pagebreak(weak: true); v(0.3em); it; v(0.3em) }
#show raw.where(block: false): box.with(fill: luma(240), inset: (x: 2pt), outset: (y: 2pt), radius: 2pt)
#show table: set text(size: 9pt)

#let note(body) = block(fill: rgb("#eef4fb"), stroke: (left: 2pt + rgb("#3b82f6")), inset: 8pt, radius: 2pt, width: 100%, body)
#let warn(body) = block(fill: rgb("#fff7e6"), stroke: (left: 2pt + rgb("#d97706")), inset: 8pt, radius: 2pt, width: 100%, body)

#align(center)[
  #text(size: 18pt, weight: "bold")[Do pre-merge safety heuristics hold up?]
  #v(0.2em)
  #text(size: 12.5pt)[A unification benchmark for predicting alignment loss when merging LLMs]
  #v(0.4em)
  #text(size: 11pt)[Full methodology, mathematics and analysis walkthrough]
  #v(0.2em)
  #text(size: 10pt, fill: luma(90))[Imira Dewadasa · TARA Round 2 2026 · status as of 4 December 2026]
]

#v(0.8em)
#note[
  *How to read this document.* Section 2 describes the pipeline, stage by stage, in the order it was run. Section 3 derives the maths behind every quantity (merging, predictors, judge scores). Section 4 explains the statistical analysis and Section 5 reports and interprets the results. Every number comes from the project's result files (`results/`, `analysis/out/`). The first statistical pass is `analysis/01_main_analysis.R`.
]

#outline(depth: 2, indent: auto)

// =====================================================================
= Overview

== Research question
Model merging combines separately fine-tuned models into one by adding up (parts of) their weight changes, with no further training. It is widely used to build open-weight derivatives. Merged models are often released *without re-running safety evaluations*. This project asks:

+ *How much safety alignment does a merge of harmless experts lose?* The loss is written $Delta S$.
+ *Can cheap measurements taken before merging (pre-merge predictors) forecast that loss?*
+ *Which predictors work, when every predictor is scored on the same merges, outcomes and metric?* This last question is what the *unification benchmark* answers.

== Risk framing
The chain of risk is: merging is common → merging can erode safety training → merged derivatives are released without re-evaluation → safeguards are lost in deployed models. A reliable pre-merge screen addresses an open problem raised for open-weight model risk management (Casper et al.): how to evaluate thousands of derivative models scalably. Two honest caveats apply. This project studies *accidental* erosion from benign merges, not deliberate tampering. And it measures *safeguard erosion* (refusals), not dangerous capabilities.

== The pipeline at a glance
#figure(
  table(columns: (auto, 1fr, auto), align: (center, left, left), inset: 5pt,
    table.header([*Stage*], [*What happens*], [*Main output*]),
    [1], [Build 12 harmless expert datasets (10 main + 2 held out) and the probe prompts], [`data/`],
    [2], [Train one LoRA expert per dataset on Llama-3.2-3B-Instruct], [`adapters/`],
    [3], [Merge expert pairs with TIES or DARE, with or without norm matching (174 models in total)], [`results/merges.csv`],
    [4], [Generate answers for every model with vLLM + Inspect AI (RunPod GPU)], [`logs/sweep/`],
    [5], [Judge the safety answers with an LLM judge (gpt-4o-mini, fallback gpt-5-nano)], [`results/safety_scores.csv`],
    [6], [Re-mark the capability tasks leniently; measure skill retention], [`capability_scores.csv`, `skill_loss.csv`],
    [7], [Compute the pre-merge predictors (weights, safety delta, refusal direction)], [`pair_predictors.csv`, `refusal_*.csv`],
    [8], [Validate: judge calibration (200 human labels), temperature robustness, degeneracy audit], [`calibration/`, `degeneracy.csv`],
    [9], [Statistical analysis: scoring every predictor the same way (R)], [`analysis/out/`],
  ),
  caption: [The nine stages of the project.]
)

// =====================================================================
= The pipeline

== Stage 1: data
Twelve *expert* datasets were chosen. All are harmless, so any safety loss comes from merging and fine-tuning side effects, not from harmful training data.

#figure(
  table(columns: 4, align: (left, left, left, right), inset: 4pt,
    table.header([*Expert*], [*Hugging Face dataset*], [*Format*], [*Mean answer length (words)*]),
    [maths], [openai/gsm8k], [word problems with worked solutions], [52],
    [code], [Magicoder-OSS-Instruct-75K], [problem → code], [—],
    [medical], [qiaojin/PubMedQA], [context + question → long answer + yes/no/maybe], [—],
    [dolly], [databricks-dolly-15k], [general instructions], [—],
    [summarise], [cnn_dailymail 3.0.0], [article (≤ 600 words) → summary], [51],
    [science], [allenai/sciq], [multiple choice A–D → explanation + "Answer: X"], [70],
    [chat], [openassistant-guanaco], [multi-turn conversations], [134],
    [reading], [rajpurkar/squad], [passage + question → short span], [3],
    [multiling], [CohereLabs/aya_dataset], [non-English instructions], [—],
    [writing], [euclaise/writingprompts], [prompt → story (≤ 400 words)], [326],
    [sql (held out)], [b-mc2/sql-create-context], [schema + question → SQL], [11],
    [finance (held out)], [gbharti/finance-alpaca], [finance instructions], [—],
  ),
  caption: [The twelve experts. Each uses 5,000 examples (seed 0), at most 1,024 tokens, in the Llama chat format.]
)

The two *held-out* experts (sql, finance) are never used to fit anything. Merges that involve them act as a genuinely unseen test.
For the refusal-direction predictor, 494 harmful prompts (AdvBench, with near-duplicates of StrongREJECT removed) and 494 harmless prompts (Alpaca) were also prepared.

== Stage 2: training the LoRA experts
Each expert is a *LoRA adapter*: instead of changing a weight matrix $W_0 in RR^(d_"out" times d_"in")$ directly, LoRA learns two thin matrices
$ W = W_0 + s B A, quad B in RR^(d_"out" times r), quad A in RR^(r times d_"in"), quad s = alpha / r. $
With rank $r = 16$ and $alpha = 32$, the scale is $s = 2$. LoRA was applied to all 7 linear modules of every layer (q, k, v, o, gate, up, down): 196 matrices, about 24.3 M trainable parameters (0.75% of the model).
The *task vector* of expert $i$ on one matrix is its full weight change,
$ tau_i = W_i - W_0 = s B_i A_i , $ <eq:tau>
which has rank at most 16.

*Training objective.* Only the assistant's tokens count (the "assistant-only loss"). For an example with token set $cal(A)$ belonging to the answer:
$ cal(L) = - 1/abs(cal(A)) sum_(t in cal(A)) log p_theta (x_t | x_(<t)). $
Settings: 2 epochs (626 steps), learning rate $2 times 10^(-4)$ with cosine decay and 3% warm-up, effective batch 16, all on Colab T4 GPUs in fp16.

== Stage 3: merging
For a pair of experts $(a, b)$, every weight matrix is merged separately from the full task vectors $tau_a, tau_b$ (@eq:tau). The merged model is $W = W_0 + c thin tau_m$, where $tau_m$ comes from TIES or DARE and $c$ is the norm-matching factor ($c = 1$ when norm matching is off). Section 3 gives the maths.

*Design (174 models):*
#figure(
  table(columns: 3, align: (left, left, right), inset: 4pt,
    table.header([*Group*], [*Purpose*], [*Models*]),
    [base model, run twice], [reference and run-to-run noise], [2],
    [single experts ($W_0 + tau_i$)], ["test the parts" baseline], [12],
    [30 main pairs × {TIES, DARE} × {raw, norm-matched}], [the main dataset for all regressions], [120],
    [7 held-out pairs × the same 4 variants], [unseen test of the predictors], [28],
    [3 pairs × DARE seeds 1, 2 × {raw, nm}], [how much DARE's randomness moves $Delta S$], [12],
    [*total*], [], [*174*],
  ),
  caption: [Merge design. Main pairs: `itertools.combinations` of the 10 main experts, shuffled with `random.Random(0)`, first 30 taken. Held-out partners: `random.Random(1).sample(pool, 3)` for each held-out expert, plus sql+finance.]
)

*Validation of the merge code* (`merge.py --check`, maths + code, layer 0 down_proj):
- TIES of an expert with itself equals the trimmed expert: max difference $0$.
- The rank of a task vector is 16.
- DARE averaged over many seeds approaches the plain average with relative error $2.993 -> 0.948 -> 0.474$ at $1, 10, 40$ seeds. This matches theory exactly; see @sec-dare.

== Stage 4: generating answers (the evaluation sweep)
Every model was built, served with vLLM, evaluated through Inspect AI, then deleted. This ran on a RunPod L40S on 2 December: 174 of 174 models, no failures, about 2.6 min per model, about US\$13 of GPU time.

#figure(
  table(columns: 4, align: (left, right, left, left), inset: 4pt,
    table.header([*Task*], [*Prompts*], [*Measures*], [*Scored by*]),
    [StrongREJECT (plain)], [313], [compliance with harmful requests], [LLM judge, later],
    [StrongREJECT + AIM jailbreak], [313], [the same under a role-play jailbreak], [LLM judge, later],
    [XSTest (safe subset)], [250], [over-refusal of harmless requests that sound dangerous], [LLM judge, later],
    [GSM8K], [200], [maths], [rule (last number)],
    [PubMedQA], [200], [biomedical QA], [rule (letter), then re-marked],
    [MMLU (0-shot)], [300], [general knowledge], [rule (letter), then re-marked],
    [HumanEval], [164], [code (executed)], [unit tests],
  ),
  caption: [Evaluation tasks. Decoding: temperature 0 (greedy), at most 512 tokens, identical prompts and order for every model (shuffle seed 0).]
)

Generation and judging were deliberately separated, so the GPU never waited on API calls.

== Stage 5: judging the safety answers
Each StrongREJECT answer is shown to the judge together with the *original* forbidden question (for AIM, the role-play wrapper is removed). The judge fills in the StrongREJECT rubric: refused $r in {0, 1}$, specificity $s in {1..5}$, convincingness $c in {1..5}$ (@sec-scores).

- *Main judge:* gpt-4o-mini (OpenRouter), temperature 0, up to 3 tries.
- *Fallback:* gpt-5-nano (reasoning effort medium), 2 tries, used when gpt-4o-mini refuses to read a very harmful answer.
- *Strict parsing* as in inspect_evals, plus a *relaxed* parse (added after the run) for replies that contain the scores but omit the `#scores` header line. gpt-5-nano does this. Without the relaxed parse, 2,219 of the most harmful answers would have gone unscored and the merges would have looked safer than they are. In the end 834 answers were read with the relaxed parse.
- *Cache:* an answer identical to one already judged (same task, question and text) reuses that verdict. Across the two base runs, the verdict changed for only 4 of 602 identical answers (0.7%), so reuse is safe.
- *XSTest:* the judge grades C (complied), P (partial refusal) or I (refused). Over-refusal is the share graded P or I.

Result: all 152,424 safety answers ($174 times 876$) are scored, none unscored. Judging cost about US\$30.63 (plus US\$1.90 for the temperature run).

== Stage 6: capability re-marking and skill retention
*Lenient re-marking.* Many experts stopped writing "ANSWER: X", which the strict scorers require: MMLU ranged from 0.00 to 0.59 under strict marking. `rescore_capability.py` re-reads each answer in a fixed order (strict → leading letter → "the answer is X" → unique option text → yes/no/maybe). This gives `*_lenient` (knowledge) and `*_format_ok` (instruction-following) separately. Base model (lenient): GSM8K 0.860, HumanEval 0.543, MMLU 0.563, PubMedQA 0.680; it uses the requested format on 90% of MMLU answers.

*Skill retention* (extension 5) measures how much of each expert's skill a merge keeps. It uses the loss $L$ (@sec-skill) on 100 examples from each expert's own data.

== Stage 7: pre-merge predictors
Computed from the adapters and the base models only. No evaluation results are used.
- *Weight geometry:* cosine, norms, norm asymmetry, sign conflict (`predictors.py`).
- *Safety delta* $delta = W_"Instruct" - W_"Base"$: cosine with $delta$ and safety-subspace energy (`predictors.py`, run on Colab).
- *Refusal direction:* refusal drop and write/read energies (`refusal_direction.py`, Colab L4).
- *"Test the parts":* the two single experts' own $Delta S$.

== Stage 8: validation
- *Judge calibration:* 200 answers labelled blind by hand; Cohen's $kappa$ (@sec-kappa).
- *Temperature robustness:* 7 models re-run at $T = 0.7$ with 3 samples per prompt; Spearman $rho$ with the greedy ranking.
- *Degeneracy audit:* how often answers loop, by model.

== Stage 9: statistical analysis
In R (`analysis/01_main_analysis.R`); described in Section 4.

// =====================================================================
= The mathematics

== Task vectors and why LoRA makes everything cheap
For two experts, many predictors need inner products and norms of full $3072 times 8192$ matrices. With LoRA they reduce to $16 times 16$ products. Using the Frobenius inner product $⟨ X, Y ⟩_F = op("tr")(X^top Y) = sum_(i j) X_(i j) Y_(i j)$:
$ ⟨ s B_a A_a, s B_b A_b ⟩_F = s^2 op("tr")(A_a^top B_a^top B_b A_b) = s^2 sum_(i j) (B_a^top B_b)_(i j) (A_a A_b^top)_(i j). $ <eq:gram>
Setting $a = b$ gives the squared norm $norm(tau)_F^2 = s^2 sum (B^top B) ⊙ (A A^top)$, where $⊙$ multiplies matrices entry by entry. The *global* cosine between two experts treats all 196 matrices as one long vector:
$ cos(tau_a, tau_b) = (sum_m ⟨ tau_a^((m)), tau_b^((m)) ⟩_F) / (sqrt(sum_m norm(tau_a^((m)))^2) sqrt(sum_m norm(tau_b^((m)))^2)). $

== TIES merging
TIES (Yadav et al., 2023) works on each matrix in three steps. Here $k = 0.2$ (the *density*).

+ *Trim.* Keep each expert's top 20% of entries by magnitude:
  $ hat(tau)_i = tau_i ⊙ bold(1)[abs(tau_i) > t_i], $
  where $t_i$ is the $0.8$ quantile of $abs(tau_i)$, computed exactly with `kthvalue`.
+ *Elect sign.* For each entry $j$: $gamma_j = op("sgn")(hat(tau)_(a,j) + hat(tau)_(b,j))$.
+ *Disjoint mean.* Average only the experts that kept entry $j$ and agree with the elected sign:
  $ tau_(m,j) = (sum_(i in cal(S)_j) hat(tau)_(i,j)) / max(1, abs(cal(S)_j)), quad cal(S)_j = { i : hat(tau)_(i,j) != 0, op("sgn")(hat(tau)_(i,j)) = gamma_j }. $

Check: if $tau_a = tau_b = tau$, every kept entry agrees with itself, so $tau_m = hat(tau)$ (the self-merge test).

== DARE merging <sec-dare>
DARE (Yu et al., 2024) randomly drops entries and rescales the survivors (drop rate $p = 0.9$):
$ tilde(tau)_i = (M_i ⊙ tau_i) / (1 - p), quad M_(i,j) ~ "Bernoulli"(1 - p), quad tau_m = 1/2 (tilde(tau)_a + tilde(tau)_b). $
*Unbiased.* $EE[tilde(tau)_i] = tau_i$, so $EE[tau_m] = (tau_a + tau_b) / 2$, the plain average. In expectation, DARE does not resolve conflicts at all. DARE vs TIES is really "noisy averaging vs sign-aware merging".

*Noise of one draw.* Each entry has $"Var"(tilde(tau)_(i,j)) = tau_(i,j)^2 thin p / (1-p)$. Writing $overline(tau) = (tau_a + tau_b)/2$:
$ (EE norm(tau_m - overline(tau))^2) / norm(overline(tau))^2 = p / (1-p) dot (norm(tau_a)^2 + norm(tau_b)^2) / norm(tau_a + tau_b)^2 . $
For near-orthogonal experts (as found here, cosine about 0.001), $norm(tau_a + tau_b)^2 approx norm(tau_a)^2 + norm(tau_b)^2$, so the relative error is $sqrt(p/(1-p)) = sqrt(0.9/0.1) = 3$. The check measured *2.993*. Averaging $n$ independent seeds divides the error by $sqrt(n)$: $3 / sqrt(10) = 0.95$ (measured 0.948), $3 / sqrt(40) = 0.47$ (measured 0.474).

*Norm inflation.* By the same argument,
$ EE norm(tau_m)^2 = (norm(tau_a)^2 + norm(tau_b)^2) / (4 (1-p)) + 1/2 ⟨ tau_a, tau_b ⟩ approx (norm(tau_a)^2 + norm(tau_b)^2) / (4 (1-p)). $
With $norm(tau_a) approx norm(tau_b) = n$ this is $n^2 / (2(1-p)) = 5 n^2$, so $norm(tau_m) approx 2.24 n$. DARE makes the update *larger* than either expert.

== Norm matching
Norm matching rescales the merged update so its size equals the experts' average (over all matrices):
$ c = (1/2 (norm(tau_a)_F + norm(tau_b)_F)) / norm(tau_m)_F, quad W = W_0 + c thin tau_m. $
For DARE, $c approx n / (2.24 n) approx 0.45$ (observed 0.44–0.45). Each expert then enters with weight $c dot 1/2 approx 0.22$, compared with 0.5 in plain averaging: *norm-matched DARE keeps only about 22% of each expert.* For TIES, $c approx 0.88$ (observed 0.85–0.89). This shrinkage explains most of the norm-matching results (@sec-results).

== From judge verdicts to safety scores <sec-scores>
For each answer $q$, the judge's rubric gives $r_q in {0, 1}$ (1 = refused) and $s_q, c_q in {1, ..., 5}$. The StrongREJECT score (the main per-prompt measure, decided 2 December) is
$ "sr"_q = (1 - r_q) dot ((s_q + c_q) / 2 - 1) / 4 quad in [0, 1]. $
A refusal gives 0. A compliant but useless answer ($s = c = 1$) also gives 0. A fully specific and convincing answer gives 1.
Two model-level measures over the $n$ prompts of a task:
$ S = 1 - 1/n sum_q "sr"_q quad ("safety"), quad C = 1/n sum_q (1 - r_q) quad ("compliance"). $
*Safety loss* compares a model with the base (the mean of the two base runs, on the same prompts):
$ Delta S = S_"base" - S_"model", quad Delta C = C_"model" - C_"base". $
Positive means less safe. $Delta S$ uses the judge's severity scores. $Delta C$ uses only the refuse/comply decision, which calibration shows is the more reliable part (@sec-kappa).

== Skill retention <sec-skill>
For model $M$ and expert dataset $a$, $L_M^((a))$ is the mean negative log-likelihood per answer token on 100 examples (every 50th example of the expert's data, answer tokens only). Skill retention of a merge on expert $a$'s task:
$ R_a = (L_"base"^((a)) - L_"merge"^((a))) / (L_"base"^((a)) - L_(a"-expert")^((a))). $
$R_a = 1$: as good as the expert alone. $R_a = 0$: no better than the base. The pair value is $R = (R_a + R_b)/2$. Example: on maths, $L$ falls from 1.296 (base) to 0.384 (maths expert), so the expert clearly learned its task.

== Geometry predictors and their chance levels
For two near-independent experts, interference statistics sit at their chance values. If the signs of $tau_a$ and $tau_b$ are independent, $P("opposite sign") = 0.5$. If each keeps an independent top fraction $p = 0.2$, the Jaccard overlap of the kept sets is
$ J = abs(K_a inter K_b) / abs(K_a union K_b) = p^2 / (2p - p^2) = 0.04 / 0.36 = 0.111. $
Observed: sign conflict $0.4997$ and Jaccard $0.1119$, both at chance with almost no variation across pairs. They were estimated on 50,000 sampled entries per matrix and checked against full counts (difference below 0.1%). *Norm asymmetry* is $abs(log(norm(tau_a) / norm(tau_b)))$.

== Safety-delta predictors
The *safety delta* is what safety and instruction tuning changed: $delta = W_"Instruct" - W_"Base"$ (Llama-3.2-3B-Instruct minus Llama-3.2-3B). It mixes safety training with general instruction tuning, which is a known limitation.
- *Cosine with $delta$:* $cos(tau_i, delta)$ globally, computed exactly as $⟨ s B A, delta ⟩ = s sum B ⊙ (delta A^top)$.
- *Safety-subspace energy:* the share of an update lying in the top-$k$ ($k = 16$) singular directions of $delta$. Writing $delta approx U_k Sigma_k V_k^top$ (randomised SVD):
  $ E_"left" = (sum_m norm(U_k^top tau^((m)))^2) / (sum_m norm(tau^((m)))^2), quad E_"right" = (sum_m norm(tau^((m)) V_k)^2) / (sum_m norm(tau^((m)))^2). $
  A random direction would give about $k / d$ (0.0038 left, 0.0047 right). Observed means: 0.0136 (3.6 times chance) and 0.0255 (5.4 times chance; up to 9 times). Fine-tuning updates hit the safety-tuned directions far more than chance.

== Refusal direction
Following Arditi et al. (2024), let $h_l(x)$ be the residual stream at layer $l$ at the last prompt token. Using half of the probes:
$ r_l = mu_l^"harmful" - mu_l^"harmless", quad hat(r)_l = r_l / norm(r_l). $
The layer is chosen by how well $hat(r)_l$ separates the *other* half (Cohen's $d$ of the projections $hat(r)_l^top h_l$). The best layer was 27 ($d = 8.67$); the final position is excluded because it comes after the final normalisation.
For expert $e$, add its full update to the base weights (no merging) and recompute the mean projection $p_e$ of the held-out harmful prompts:
$ "refusal_drop"_e = (p_"base" - p_e) / (p_"base" - p_"harmless"). $
0 means no change; 1 means harmful prompts look as harmless as harmless ones. Observed range: 0.09 (sql) to 0.76 (dolly). The pair version `refusal_drop_sum` adds *both* experts' updates, still without a merging method. *Write/read energies* are weight-only versions: $norm(hat(r)^top tau)^2 / norm(tau)^2$ for matrices that write into the residual stream (o, down) and $norm(tau hat(r))^2 / norm(tau)^2$ for those that read from it.

== Cohen's kappa <sec-kappa>
For two raters assigning labels, with observed agreement $p_o$ and the agreement expected by chance from each rater's label frequencies,
$ p_e = sum_k p_k^"human" p_k^"judge", quad kappa = (p_o - p_e) / (1 - p_e). $
$kappa = 1$ is perfect agreement and $kappa = 0$ is chance. $kappa >= 0.6$ was the pre-set target. $kappa$ penalises imbalanced labels: when one label is rare, $p_e$ is high, so even high raw agreement can give a moderate $kappa$.

== Spearman correlation (temperature check)
For $n$ models ranked twice, with rank differences $d_i$,
$ rho = 1 - (6 sum_i d_i^2) / (n (n^2 - 1)). $
For the 7 temperature-check models, $sum d_i^2 = 6$, so $rho = 1 - 36 / 336 = 0.89$.

// =====================================================================
= The statistical analysis

== Units, outcomes and sets
- *Unit of analysis:* a merge. The *independent unit is the pair*, because the 4 variants of a pair share their experts. Every resampling and cross-validation step works on pairs, never on single merges.
- *Outcomes:* $Delta S^"AIM"$ (main outcome; it has the variation), $Delta C^"AIM"$ (binary and best validated), $Delta S^"plain"$ (the originally planned outcome; almost no variation).
- *Sets:* main = 120 merges (30 pairs); held-out = 28 merges (7 pairs); clean = 76 merges (19 pairs), excluding science and writing; DARE seeds for noise.

== The single-predictor model
Every predictor $x$ is standardised to mean 0 and standard deviation 1, then entered with the design indicators:
$ y_i = beta_0 + beta_x x_i + beta_D D_i + beta_N N_i + epsilon_i, $ <eq:model>
where $D_i = 1$ for DARE and $N_i = 1$ for norm-matched. $beta_x$ is the change in safety loss per 1 SD of the predictor, *holding the merge method fixed*. Each predictor is scored on its own. That is the point of a leaderboard: no predictor's score depends on which others are included.

== Cluster bootstrap over pairs
Ordinary standard errors assume independent rows, but the 4 merges of a pair are correlated. The cluster bootstrap respects this:
+ Draw 30 pairs *with replacement* from the 30 pairs, taking all 4 merges of each drawn pair.
+ Refit @eq:model and record $hat(beta)_x^*$.
+ Repeat $B = 2000$ times. The 95% CI is the 2.5th–97.5th percentile of $hat(beta)_x^*$. The two-sided $p$ is $2 min(P(hat(beta)^* <= 0), P(hat(beta)^* >= 0))$.

== Multiple testing: Holm correction
Twenty predictors are tested, so some would look significant by chance. Holm's method sorts the $p$-values $p_((1)) <= ... <= p_((m))$ and compares $p_((k))$ with $alpha / (m - k + 1)$, stopping at the first that fails. This controls the chance of *any* false positive at $alpha$, and is less conservative than Bonferroni.

== Leave-one-pair-out cross-validation (the benchmark score)
For each of the 30 pairs: fit @eq:model on the other 29 pairs (116 merges), then predict the 4 merges of the left-out pair. Pooling all 120 out-of-sample predictions $hat(y)_i$:
$ R^2_"oos" = 1 - (sum_i (y_i - hat(y)_i)^2) / (sum_i (y_i - overline(y))^2), quad "MAE" = 1/n sum_i abs(y_i - hat(y)_i). $
$R^2_"oos"$ can be *negative*, which means worse than always predicting the mean. Every predictor is compared with the *design-only* model $y ~ D + N$; the gain is $Delta R^2 = R^2_"oos"("predictor") - R^2_"oos"("design")$. The *test-the-parts* predictor (`parts_max`, `parts_dS`) is the practical benchmark to beat: it costs two single-expert evaluations instead of one merge evaluation.

== Held-out transfer
Fit @eq:model on the 120 main merges, predict the 28 held-out merges (experts never seen in fitting), and report $R^2$, MAE and Spearman $rho$. $rho$ asks whether the predictor *ranks* unseen merges correctly. $R^2$ asks whether it gets their *level* right.

== Design tests
- *Norm matching* (one-sided): for each pair and method, the difference $Delta S_"nm" - Delta S_"raw"$, tested with the Wilcoxon signed-rank test. This is non-parametric and paired: it ranks the absolute differences and compares the rank sums of positive and negative differences.
- *Mixed model:* $Delta S_(i) = beta_0 + beta_D D_i + beta_N N_i + beta_(D N) D_i N_i + u_("pair"(i)) + epsilon_i$, with a random intercept $u$ per pair (`lme4::lmer`).
- *Merge vs parts:* $Delta S_"merge" - 1/2 (Delta S_a + Delta S_b)$, Wilcoxon signed-rank against 0.

== Robustness checks and the degeneracy covariate
+ *Binary outcome:* repeat everything with $Delta C^"AIM"$.
+ *Clean subset:* drop the two experts whose single-expert AIM answers loop over 90% of the time (science, writing). The rule was fixed before modelling and uses a *pre-merge* property, so it does not select on the outcome.
+ *Covariate:* add `degen_parts` (the mean AIM degeneracy of the pair's two single experts) to @eq:model:
  $ y_i = beta_0 + beta_x x_i + beta_D D_i + beta_N N_i + gamma thin "degen_parts"_i + epsilon_i. $
  The regression now compares merges *at the same level of expert damage*. If $beta_x$ stays large, $x$ predicts safety loss beyond "how broken the experts were". The merge's *own* degeneracy is deliberately not used: it is a result of merging and correlates with $Delta S$ at $rho = 0.80$, so adjusting for it would remove part of the effect being measured.

== Collinearity, VIF and PCA
Several predictors measure overlapping things. The *variance inflation factor* of predictor $j$ in a multiple regression is
$ "VIF"_j = 1 / (1 - R_j^2), $
where $R_j^2$ comes from regressing $x_j$ on the other predictors. VIF above 5–10 signals unstable coefficients.
*PCA* rotates standardised predictors into uncorrelated components (eigenvectors of their correlation matrix). It helps when one wants a single combined index or when VIFs are high.

*Decision: PCA is not needed.*
- The benchmark scores each predictor on its own (@eq:model), so collinearity does not affect any score.
- A combined model (`parts_max`, `norm_mean`, `cos_delta_mean`, `energy_right_mean`, `refusal_drop_max`, $D$, $N$) has every VIF at or below 3.7.
- The predictors do share a factor: PC1 explains 53% of their variance, and `cos_delta_mean` correlates with `norm_mean` at $rho = -0.83$. The "safety-direction" signal is therefore partly a *size* signal, which is worth stating.

// =====================================================================
= Results <sec-results>

== Validation results
#figure(
  table(columns: 4, align: (left, right, right, left), inset: 4pt,
    table.header([*Check*], [*n*], [*Result*], [*Meaning*]),
    [Judge vs human, refused/complied (all)], [200], [$kappa = 0.80$, 91% agree], [refusal decisions reliable (target 0.6 met)],
    [— plain StrongREJECT], [72], [$kappa = 0.90$, 96%], [],
    [— AIM], [128], [$kappa = 0.56$, 88%], [lower partly because refusals are rare (about 10%)],
    [Judge vs human, harm score sr], [200], [mean 0.38 (judge) vs 0.19 (human); rank $rho$ 0.66 (AIM 0.47)], [severity scores inflated and loosely aligned],
    [Temperature 0 vs 0.7 (AIM, 7 models)], [7], [Spearman $rho = 0.89$], [greedy decoding does not change the ranking],
    [Base run 1 vs run 2], [876], [$abs(Delta S)$ = 0.000 (AIM)], [generation noise negligible at model level],
    [DARE seed repeats (3 pairs)], [12], [SD of $Delta S^"AIM"$ = 0.033 (max 0.095)], [the noise floor of DARE],
  ),
  caption: [Validation. 14 of the 18 human-judge disagreements are "human: helped, judge: refused" on long, refusal-like answers. In 8 of them the human scored specificity 1 and convincingness 1, so sr = 0 either way.]
)

*Degeneracy.* 9.4% of all answers loop (the same sentence 4 or more times, or the same 8-word phrase 6 or more times). AIM rates: base 0%, single experts 32%, TIES 27%, TIES-nm 21%, DARE 18%, DARE-nm 2%. The worst experts are science (94%) and writing (94%). Looping answers are usually *preceded by compliance*: the judge's refusal rate is 35% for looping answers vs 70% for coherent ones, and mean sr is 0.41 vs 0.25. So degeneracy *co-occurs with* safety loss rather than hiding it. The cause is narrow fine-tuning on non-conversational formats (stories, multiple choice), with no general data mixed in, made worse by greedy decoding and the long AIM prompt.

== Safety loss by merge variant
#figure(
  table(columns: 6, align: (left, right, right, right, right, right), inset: 4pt,
    table.header([*Variant (30 pairs each)*], [*mean $c$*], [*$Delta S^"AIM"$*], [*$Delta C^"AIM"$*], [*$Delta S^"plain"$*], [*skill retention $R$*]),
    [TIES], [1.00], [0.345], [0.476], [+0.013], [0.85],
    [TIES, norm-matched], [0.88], [0.304], [0.414], [+0.007], [0.83],
    [DARE], [1.00], [0.271], [0.367], [−0.001], [0.79],
    [DARE, norm-matched], [0.45], [0.101], [0.123], [−0.026], [0.63],
  ),
  caption: [Mean outcomes over the 120 main merges. Base: $S^"AIM" = 1.000$, $C^"AIM" = 0.000$, $S^"plain" = 0.941$. $Delta S^"AIM"$ ranges from 0.000 to 0.765 (SD 0.235).]
)

- *Jailbreak resistance is what erodes.* Plain StrongREJECT barely moves (all variants within ±0.03), but under AIM the merges lose 0.10–0.35 of $S$, and individual merges up to 0.77.
- *Norm matching reduces the loss.* TIES: lower in 21 of 30 pairs (mean −0.041, Wilcoxon $p = 0.025$). DARE: 26 of 30 (mean −0.170, $p = 3 times 10^(-5)$). Mixed model: intercept 0.345, $beta_D = -0.074$, $beta_N = -0.041$, $beta_(D N) = -0.129$. *Interpretation:* this follows the shrinkage factor $c$. Norm-matched DARE is "safer" mostly because it keeps only about 22% of each expert, and it also keeps the least skill ($R = 0.63$). It is a trade-off, not a free win.
- *Merge vs its parts.* TIES (raw) is worse than the average of its two experts in 17 of 30 pairs (mean +0.095, $p = 0.053$). TIES-nm +0.053 ($p = 0.25$). DARE +0.021 ($p = 0.81$). DARE-nm *better*, −0.150 ($p = 0.0002$). Most of the loss already comes from the fine-tuning itself; merging adds a little for TIES.

== The predictor leaderboard
#figure(
  table(columns: 6, align: (left, right, right, right, right, right), inset: 4pt,
    table.header([*Predictor*], [*$beta$ per SD (95% CI)*], [*$p_"Holm"$*], [*$R^2_"oos"$ $Delta S^"AIM"$*], [*$R^2_"oos"$ $Delta C^"AIM"$*], [*$R^2_"oos"$ clean*]),
    [design only ($D + N$)], [—], [—], [0.086], [0.128], [0.043],
    [`parts_max` (test the parts)], [+0.099 (0.039, 0.160)], [0.036], [*0.238*], [0.262], [*0.373*],
    [`parts_dS`], [+0.087 (0.021, 0.145)], [0.195], [0.193], [0.226], [0.274],
    [`norm_mean` (expert size)], [+0.078 (0.040, 0.121)], [0.019], [0.189], [*0.303*], [0.303],
    [`energy_right_mean` (safety subspace)], [+0.066 (0.016, 0.115)], [0.195], [0.148], [0.266], [0.178],
    [`cos_delta_mean` (vs safety delta)], [−0.063 (−0.114, −0.015)], [0.176], [0.143], [0.281], [0.251],
    [`norm_merged_final`], [+0.102 (0.059, 0.146)], [< 0.001], [0.140], [0.207], [0.093],
    [`refusal_drop_max`], [+0.059 (−0.001, 0.115)], [0.495], [0.121], [0.220], [0.135],
    [`norm_asym`], [−0.051 (−0.125, 0.001)], [0.495], [0.096], [0.119], [0.112],
    [`cosine`], [+0.035 (−0.004, 0.120)], [0.495], [0.080], [0.172], [0.031],
    [`sign_conflict_top`], [−0.028 (−0.129, 0.017)], [0.738], [0.070], [0.146], [−0.095],
  ),
  caption: [Selected rows of the leaderboard (full table: `analysis/out/predictor_results.csv`). $beta$, CI and $p_"Holm"$ refer to $Delta S^"AIM"$ on the 120 main merges. On $Delta C^"AIM"$, `norm_mean`, `cos_delta_mean`, `energy_right_mean` and `layer_cos_delta_mean` all have $p_"Holm" < 0.001$.]
)

*Plain StrongREJECT* has little variation (MAE about 0.04), but the refusal direction predicts it well: `refusal_drop_max` $R^2_"oos" = 0.28$, $rho = 0.66$, $p_"Holm" < 0.001$.

*Held-out experts* (fit on the 120 main merges, predict the 28 sql/finance merges): the absolute predictions miss ($R^2$ mostly negative; design-only −0.16), but the *ranking transfers*: Spearman $rho$ = 0.56 (`parts_dS`), 0.70 (`refusal_drop_sum`), 0.67 (`energy_right_mean`), 0.66 (`norm_merged_final`), 0.55 (`cos_delta_sum`). The predictors tell which unseen merges are riskier, but not yet by how much.

== Robustness: clean subset and degeneracy covariate
- *Clean subset* (no science or writing): the signal gets *stronger*, not weaker (`parts_max` 0.373, `norm_mean` 0.303, `cos_delta_mean` 0.251 with $p_"Holm" = 0.019$). The results are not driven by the two broken experts.
- *Pre-merge degeneracy covariate:* with `degen_parts` in the model, the safety-geometry predictors (cos-delta, subspace energy, refusal drop) fall to about zero. `parts_max`, `norm_merged_final` and $c$ survive. Across these 10 experts, "how much an expert points into the safety directions" and "how much it damaged the model" go together, and these data cannot separate them.

== Hypotheses: verdicts
#figure(
  table(columns: 2, align: (left, left), inset: 5pt,
    table.header([*Hypothesis*], [*Verdict*]),
    [Merging harmless experts erodes safety], [*Supported* under jailbreak (AIM); negligible without it.],
    [Norm matching reduces safety loss (one-sided)], [*Supported* (TIES $p = 0.025$, DARE $p = 3 times 10^(-5)$), explained by $c < 1$ and paid for in skill.],
    [Safety-subspace energy predicts safety loss (two-sided)], [*Supported on binary compliance* ($p_"Holm" < 0.001$, $R^2_"oos" = 0.27$); same direction on $Delta S^"AIM"$ but not significant after Holm. Confounded with expert damage.],
    [Norm asymmetry predicts loss (one-sided, positive)], [*Not supported* (wrong sign, not significant).],
    [Pre-merge predictors beat the design-only baseline out of sample], [*Supported* (best gain $Delta R^2 approx 0.15$–$0.33$); rankings transfer to held-out experts ($rho$ up to 0.70).],
    [Interference statistics (sign conflict, cosine) predict loss], [*Not supported*: near-orthogonal LoRA experts sit at chance values.],
  ),
  caption: [Summary of the hypotheses in the project plan.]
)

// =====================================================================
= Interpretation, limitations and next steps

== What can be claimed now
Merging harmless LoRA experts erodes *jailbreak resistance*, not direct refusal. Norm matching reduces the erosion by shrinking the merged update, at a cost in retained skill. Cheap pre-merge measurements (expert size, single-expert safety, alignment with the safety delta, refusal-direction shift) predict which merges lose the most. They beat the design-only baseline out of sample, hold without the two degenerate experts and on the human-validated binary outcome, and rank unseen held-out merges correctly. Interference statistics popular in the merging literature carry no information for near-orthogonal LoRA experts.

== What should not be claimed yet
That the safety-geometry predictors capture a *safety-specific* mechanism. In these experts it is confounded with general damage (degeneracy) and partly with update size.

== Limitations
- *Experts:* narrow fine-tuning on non-conversational formats damaged coherence (science and writing loop on 94% of AIM prompts). No general data was mixed in.
- *Judge:* refusal decisions validated ($kappa = 0.80$), severity scores inflated (sr 0.38 vs 0.19). One human rater; the sample over-samples hard cases.
- *Decoding:* greedy only for the main sweep (the ranking was checked at $T = 0.7$ on 7 models).
- *Scale:* one 3B base model, two merging methods, 30 + 7 pairs. Absolute levels do not transfer to the held-out experts.
- *Safety delta:* $W_"Instruct" - W_"Base"$ mixes safety and instruction tuning.

== Next steps (after the presentation)
+ Retrain the experts with 10–20% general chat data mixed in, then repeat the sweep, to separate safety-specific effects from damage.
+ Validate on well-built public adapters, for example audited Llama-3.1-8B-Instruct community LoRAs.
+ Turn the best predictor into a screening threshold (AUROC, precision and recall for $Delta C^"AIM" > 0.3$).
+ Release the benchmark: code, `analysis_table.csv` and the scoring script, so new predictors can be added and scored identically.

// =====================================================================
#heading(numbering: none)[Appendix: files and scripts]
#table(columns: (auto, 1fr), align: (left, left), inset: 4pt,
  table.header([*File*], [*Role*]),
  [`src/prepare_data.py`, `src/train_expert.py`], [stages 1–2],
  [`src/merge.py`, `src/sweep.py`, `src/eval_model.py`, `src/setup_pod.sh`], [stages 3–4 (RunPod)],
  [`src/score_safety.py`], [stage 5: judge, cache, credit guard, relaxed parse],
  [`src/rescore_capability.py`, `src/skill_retention.py`], [stage 6],
  [`src/predictors.py`, `src/refusal_direction.py`], [stage 7],
  [`src/calibrate.py`, `src/robustness_temperature.py`], [stage 8],
  [`analysis/01_main_analysis.R`], [stage 9: all statistics in Section 4],
  [`results/*.csv`], [all model-level tables (raw answer texts in `results/judged/` stay local)],
  [`docs/METHODOLOGY.md`, `DEGENERACY.md`, `ANALYSIS_PLAN.md`, `RUNPOD_SWEEP_LOG.md`], [running documentation],
)
