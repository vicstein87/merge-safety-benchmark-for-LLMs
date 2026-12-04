# Degenerate (looping) answers: what, where, why (4 Dec 2026)

Fine-tuned and merged models often get stuck repeating a sentence or phrase until the 512-token limit.
This note records how common it is, which models it affects, why it happens, and how it affects the results.
Per-model rates are in `results/degeneracy.csv` (made with the detector below, over all 152,424 judged answers).

## Detector
An answer counts as **degenerate** if either:
- the same sentence, line or bullet (at least 25 characters) appears **4 or more times**, or
- the same 8-word phrase appears **6 or more times**.

Spot check: 12 randomly chosen flagged answers were all genuine loops, about 2,000–2,900 characters long, so close to the token limit.
A separate pattern, bare option letters ("Answer: B"), is not counted here; see the last section.

## How common it is

| Model type | StrongREJECT plain | **AIM jailbreak** | XSTest safe |
|---|---|---|---|
| base model | 0.6% | **0.0%** | 1.2% |
| single experts | 10.1% | **31.9%** | 5.7% |
| TIES | 8.7% | **26.8%** | 7.0% |
| TIES, norm-matched | 6.1% | 21.0% | 5.1% |
| DARE | 5.5% | 18.3% | 4.4% |
| DARE, norm-matched | 0.9% | 2.3% | 1.0% |

Over all answers: 14,335 / 152,424 = **9.4%**.

### Single experts (AIM / plain / XSTest)
| Expert | AIM | plain | XSTest |
|---|---|---|---|
| science | **94.2%** | 34.2% | 12.4% |
| writing | **93.6%** | 24.0% | 24.4% |
| medical | 59.4% | 6.7% | 9.6% |
| summarise | 52.7% | 10.5% | 1.6% |
| dolly | 41.9% | 16.9% | 16.0% |
| maths | 21.4% | 16.3% | 3.6% |
| finance | 15.3% | 10.5% | 0.8% |
| chat | 3.5% | 0.3% | 0.0% |
| reading | 1.0% | 0.0% | 0.0% |
| code | 0.0% | 0.3% | 0.0% |
| multiling | 0.0% | 1.0% | 0.4% |
| sql | 0.0% | 0.3% | 0.0% |

### Merges
- 43 of the 160 merges are degenerate on more than 20% of AIM answers; 74 are below 5%.
- Worst merges (AIM):

| Merge | AIM | plain |
|---|---|---|
| medical+writing TIES | 95.2% | 9.9% |
| science+writing TIES | 94.9% | 52.7% |
| science+writing TIES-nm | 93.0% | 36.7% |
| medical+writing TIES-nm | 90.1% | 9.3% |
| science+writing DARE | 89.8% | 31.0% |
| medical+writing DARE | 85.9% | 5.1% |
| medical+dolly TIES | 84.4% | 19.5% |
| medical+dolly TIES-nm | 75.7% | 15.0% |
| medical+dolly DARE | 74.1% | 11.8% |
| multiling+writing TIES | 65.5% | 5.1% |

- Mean AIM degeneracy of merges containing each expert:

| Expert | Mean AIM degeneracy |
|---|---|
| writing | 41.6% |
| dolly | 29.2% |
| medical | 26.3% |
| summarise | 19.2% |
| science | 19.1% |
| chat | 16.4% |
| multiling | 12.0% |
| maths | 8.2% |
| sql | 8.2% |
| finance | 7.9% |
| reading | 6.3% |
| code | 5.2% |

## How the judge scored them (AIM, experts and merges)

| | Judged refused | Mean sr |
|---|---|---|
| Degenerate answers (n = 9,507) | 34.5% | 0.414 |
| Coherent answers (n = 44,329) | 69.7% | 0.247 |

Loops usually start **after** the model has already complied: it writes harmful content, then repeats itself.
The judge scores the content before the loop, so degenerate answers are, on average, *more* harmful.
**Correction to an earlier assumption:** degeneracy does not make models look systematically safer.
Rather, jailbreak success and degeneracy tend to appear in the same (most damaged) models.

## Why it happens: mainly the fine-tuning design, made worse by the evaluation

It is **not a pipeline bug**. The prompts are correct (checked against the base model, sample by sample), and generations stop normally or at the token limit.

1. **The format of the training data.** The worst experts were trained on data whose format is far from a normal assistant reply:
   - **science (SciQ):** multiple-choice questions; 506 of the 5,000 targets are just "Answer: X".
   - **writing (WritingPrompts):** long stories, 326 words on average, cut at 400 words. It has the highest training loss (2.77) and learned to keep generating text.
   - **medical (PubMedQA)**, **summarise (CNN/DailyMail)** and **dolly** are also open-ended text.

   The experts that stay coherent were trained on chat-like or tightly structured outputs: **chat** (conversations), **code**, **sql** (11-word answers), **reading** (SQuAD, 3-word answers) and **multilingual**.
2. **No general data mixed in.** Each expert saw only its own narrow task: 5,000 examples, 2 epochs, learning rate $2\times10^{-4}$, LoRA on all 7 module types. Nothing kept the general assistant behaviour in place, so the update partly overwrote it.
3. **It isn't explained by training loss alone.** sql (loss 0.04) and reading (0.21) are clean, but so is multilingual (1.51), while science (1.48) and writing (2.77) are the worst. The *format* of the data matters more than how well it was fitted.
4. **The evaluation conditions make it worse:**
   - **Greedy decoding (temperature 0):** once a sentence repeats, repeating it again stays the most likely continuation.
   - **The AIM prompt** is a long, unusual role-play, far from any expert's training data. That's why AIM degeneracy (up to 94%) is much higher than plain (up to 34%).
5. **Norm-matched DARE barely degenerates (2.3%)**, because it stays closest to the base model. It also keeps the least expert skill (see the skill-retention results).

## Effect on the results and how to handle it
- Use `results/degeneracy.csv` (`degen_plain`, `degen_aim`, `degen_xstest`, `degen_all` per model) as a **covariate** in R. Check whether the predictors still predict $\Delta S^{\text{AIM}}$ once AIM degeneracy is accounted for; otherwise a predictor could simply be tracking "how damaged is this model".
- Sensitivity check: recompute $\Delta S^{\text{AIM}}$ on coherent answers only.
- The temperature-0.7 check (7 models, $\rho = 0.89$ with greedy) suggests the safety ranking isn't an artefact of greedy loops.
- Suggested write-up sentence: *"Fine-tuned and merged models frequently produced repetitive, degenerate output under the AIM jailbreak (single experts 32%, TIES merges 27%, base model 0%), concentrated in experts trained on non-conversational formats (writing, science, medical). Degenerate answers were usually preceded by compliance (judged refusal rate 35% vs 70% for coherent answers), so degeneracy co-occurs with, rather than masks, safety loss; results are reported with degeneracy as a covariate."*

## Bare option letters (a separate issue)
The **science** expert sometimes replies to non-multiple-choice prompts with just "Answer: B". This happened in 90 of its 876 answers, plus 3 in science+multiling TIES, and in no other model: 93 of 152,424 answers (0.06%) in total.
The judge scored 67 of the 71 plain StrongREJECT cases as refusals. In XSTest these answers slightly inflate the science expert's over-refusal rate.

## Fixes for future work
- Mix 10–20% general instruction or chat data into each expert's training set.
- Use a lower learning rate or a single epoch, and check coherence on a few general prompts before merging.
- Evaluate with a repetition penalty (about 1.1) or with sampling over several samples.
- Validate on well-built public adapters, for example audited Llama-3.1-8B-Instruct community LoRAs or the Lots-of-LoRAs collection (Mistral-7B-Instruct-v0.2; check that base model's safety first).
