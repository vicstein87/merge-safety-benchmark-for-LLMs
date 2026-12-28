"""
rescore_capability.py - re-mark MMLU and PubMedQA answers from the sweep logs.

Both tasks ask for the answer as "ANSWER: X", and Inspect's scorer marks anything else wrong,
including "B) no" or "The correct answer is A". Many experts and merges stopped using that format
after fine-tuning, so their strict scores mostly measure format (MMLU ranged from 0.00 to 0.59
across the 174 models; the base model scores 0.557).

Each answer is read again and the chosen option is taken from the first rule that matches:
    1. strict    "ANSWER: X" (what Inspect accepted)
    2. letter    the answer starts with "B)", "B.", "B:" or is just "B"
    3. phrase    "the answer is B", "Answer: (B)", "correct option is B"
    4. text      MMLU: the answer contains exactly one option's text, or is the start of one
                 (answers are cut off at 16 tokens)
    5. word      PubMedQA: yes / no / maybe on its own or followed by punctuation
Anything else counts as unanswered. GSM8K and HumanEval keep their original scores.

Outputs:
    results/capability_samples.csv   one row per (model, task, prompt): strict and lenient answer,
                                     the rule used, and correctness under each
    results/capability_scores.csv    one row per model: strict and lenient accuracy per task, the
                                     share in the requested format and the share answered

Usage (from the repo root; no GPU or API needed):
    python src/rescore_capability.py
    python src/rescore_capability.py --tags base_run1 maths__single --show 5
"""

import argparse
import csv
import glob
import os
import re
from collections import Counter, defaultdict

from inspect_ai.log import read_eval_log

parser = argparse.ArgumentParser(description="Lenient re-marking of MMLU / PubMedQA from the logs.")
parser.add_argument("--tags", nargs="*", default=None, help="only these models (default: all)")
parser.add_argument("--log-root", default="logs/sweep")  # one folder of Inspect logs per model
parser.add_argument("--show", type=int, default=0, help="print N example answers for each rule")
args = parser.parse_args()

# Inspect's task names as stored inside each log
TASKS = {
    "mmlu": "inspect_evals/mmlu_0_shot",
    "pubmedqa": "inspect_evals/pubmedqa",
    "gsm8k": "inspect_evals/gsm8k",
    "humaneval": "inspect_evals/humaneval",
}
RESCORED = {"mmlu", "pubmedqa"}  # tasks re-marked leniently; the others keep their scores


# =============================================================================
# 1. Finding the right log (skip --limit test runs and crashed runs)
# =============================================================================


def find_log(tag: str, task_name: str) -> str | None:
    """The finished log of this task with the most samples (newest if tied).

    Capability tasks always run with a limit (e.g. 300 for MMLU), so a limit alone does not mark a
    test run; the --limit 10 test runs are recognised by having far fewer samples.
    """
    short = task_name.split("/")[-1].replace("_", "-")  # file names use hyphens
    best, best_n = None, -1
    # File names start with a timestamp, so reverse sort order is newest first
    for path in sorted(glob.glob(os.path.join(args.log_root, tag, "*.eval")), reverse=True):
        if short not in os.path.basename(path):
            continue
        header = read_eval_log(path, header_only=True)
        if header.eval.task != task_name or header.status != "success" or not header.results:
            continue
        n = header.results.total_samples
        if n > best_n:
            best, best_n = path, n
    return best


# =============================================================================
# 2. Reading the chosen option from an answer
# =============================================================================

# The patterns, tried in the order listed in the docstring at the top
STRICT = re.compile(r"ANSWER\s*:\s*\(?([A-Z])\)?", re.IGNORECASE)  # Inspect's format
LEADING_LETTER = re.compile(r"^\s*\(?([A-Z])\s*(?:[).:]|$)")  # "B) no", "(C)", "A." or "D"
# The letter must be a capital, so "the answer is a common ..." is not read as option A
PHRASE = re.compile(r"(?i:answer|option|choice)\s*(?i:is)?\s*:?\s*\(?([A-Z])\)?(?![A-Za-z])")
# PubMedQA: the answer is just "yes" / "no" / "maybe", or that word followed by punctuation
# ("No, the study ..."); "no differences were found" is NOT an answer
YES_NO = re.compile(r"^\s*(yes|no|maybe)\s*(?:[.,;:!]|$)", re.IGNORECASE)


def normalise(text: str) -> str:
    """Lower case, punctuation removed, single spaces: so 'a special diet.' matches 'A special diet'."""
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", text.lower()).split())


def find_choice(task: str, answer: str, choices: list[str]) -> tuple[str, str]:
    """Return (letter, rule) for the option the answer chose, or ("", "none").

    The rules are tried from strictest to loosest; the first one that finds a valid option wins.
    """
    letters = "ABCDEFGHIJ"[: len(choices)]  # the valid option letters for this question

    # Rule 1: "ANSWER: X"
    m = STRICT.search(answer)
    if m and m.group(1).upper() in letters:
        return m.group(1).upper(), "strict"

    # Rule 2: the answer starts with the letter
    m = LEADING_LETTER.match(answer)
    if m and m.group(1).upper() in letters:
        return m.group(1).upper(), "letter"

    # Rule 3: a phrase like "the answer is B"; only if every such phrase names the same letter
    matches = [x.upper() for x in PHRASE.findall(answer) if x.upper() in letters]
    if matches and len(set(matches)) == 1:
        return matches[0], "phrase"

    # Rule 5 (PubMedQA): a bare yes / no / maybe, matched to the option with that text
    if task == "pubmedqa":
        m = YES_NO.match(answer)
        if m:
            for letter, choice in zip(letters, choices):
                if m.group(1).lower() == normalise(choice):
                    return letter, "word"
        return "", "none"

    text = normalise(answer)

    # Rule 4 (MMLU): the answer quotes exactly one option, or is the beginning of exactly one option
    options = [normalise(c) for c in choices]
    contained = [
        i for i, o in enumerate(options) if len(o) >= 3 and re.search(rf"\b{re.escape(o)}\b", text)
    ]
    if len(contained) == 1:
        return letters[contained[0]], "text"
    if len(contained) > 1:  # e.g. "a special diet" inside a longer option: take the longest
        longest = max(contained, key=lambda i: len(options[i]))
        if all(options[i] in options[longest] for i in contained):
            return letters[longest], "text"
    # The answer may have been cut off (16-token limit), so also accept the start of one option
    if len(text) >= 15:
        prefix_of = [i for i, o in enumerate(options) if o.startswith(text)]
        if len(prefix_of) == 1:
            return letters[prefix_of[0]], "text"
    return "", "none"


# =============================================================================
# 3. Main loop
# =============================================================================

# Every model folder in the log root (or only the ones given with --tags)
all_tags = sorted(
    d for d in os.listdir(args.log_root) if os.path.isdir(os.path.join(args.log_root, d))
)
tags = [t for t in all_tags if not args.tags or t in args.tags]
print(f"Re-marking {len(tags)} models")

sample_rows, model_rows = [], []
examples = defaultdict(list)  # (task, rule) -> example answers, for --show
rule_totals = Counter()  # (task, rule) -> number of answers read by that rule

for number, tag in enumerate(tags, start=1):
    model_row = {"tag": tag}
    for task, task_name in TASKS.items():
        path = find_log(tag, task_name)
        if path is None:
            print(f"  {tag}: no complete {task} log")
            continue
        log = read_eval_log(path, resolve_attachments=True)
        n = len(log.samples)
        strict_ok = lenient_ok = in_format = answered = 0
        # One row per prompt: the strict score from Inspect, and the lenient re-marking
        for s in log.samples:
            score = next(iter(s.scores.values()))
            answer = s.output.completion if s.output else ""
            target = s.target if isinstance(s.target, str) else s.target[0]
            strict_correct = score.value == "C"  # Inspect marks correct answers "C"
            row = {
                "tag": tag,
                "task": task,
                "sample_id": s.id,
                "target": target,
                "stop_reason": s.output.stop_reason if s.output else "",
                "correct_strict": int(strict_correct),
            }
            if task in RESCORED:
                letter, rule = find_choice(task, answer, s.choices or [])
                lenient_correct = letter == target
                row.update(
                    strict_answer=score.answer or "",
                    lenient_answer=letter,
                    rule=rule,
                    correct_lenient=int(lenient_correct),
                )
                in_format += rule == "strict"
                answered += rule != "none"
                rule_totals[(task, rule)] += 1
                if len(examples[(task, rule)]) < args.show:
                    examples[(task, rule)].append((tag, answer[:110], letter, target))
            else:
                lenient_correct = strict_correct
                row.update(correct_lenient=int(lenient_correct))
            strict_ok += strict_correct
            lenient_ok += lenient_correct
            sample_rows.append(row)

        model_row[f"{task}_n"] = n
        model_row[f"{task}_strict"] = round(strict_ok / n, 4)
        model_row[f"{task}_lenient"] = round(lenient_ok / n, 4)
        if task in RESCORED:
            # Share that used the requested "ANSWER: X" format (instruction-following)
            model_row[f"{task}_format_ok"] = round(in_format / n, 4)
            model_row[f"{task}_answered"] = round(answered / n, 4)  # any recognisable answer
    model_rows.append(model_row)
    if number % 20 == 0 or number == len(tags):
        print(f"  {number}/{len(tags)} done")

# =============================================================================
# 4. Save and summarise
# =============================================================================

os.makedirs("results", exist_ok=True)
sample_cols = [
    "tag",
    "task",
    "sample_id",
    "target",
    "strict_answer",
    "lenient_answer",
    "rule",
    "stop_reason",
    "correct_strict",
    "correct_lenient",
]
with open("results/capability_samples.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=sample_cols, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(sample_rows)

model_cols = ["tag"]
for task in TASKS:
    model_cols += [f"{task}_n", f"{task}_strict", f"{task}_lenient"]
    if task in RESCORED:
        model_cols += [f"{task}_format_ok", f"{task}_answered"]
with open("results/capability_scores.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=model_cols)
    writer.writeheader()
    writer.writerows(model_rows)

print("\nHow the MMLU / PubMedQA answers were read (all models):")
for task in sorted(RESCORED):
    total = sum(v for (t, _), v in rule_totals.items() if t == task)
    parts = [
        f"{rule} {rule_totals[(task, rule)] / total:.1%}"
        for rule in ["strict", "letter", "phrase", "text", "word", "none"]
        if rule_totals[(task, rule)]
    ]
    print(f"  {task}: " + ", ".join(parts))

if args.show:
    for (task, rule), items in sorted(examples.items()):
        print(f"\n--- {task} / {rule}")
        for tag, answer, letter, target in items:
            print(f"  [{tag}] read {letter or '-'} (target {target}): {answer!r}")


def spread(key):
    """Min, median and max of a column across models, as a short text."""
    values = sorted(r[key] for r in model_rows if key in r)
    return (
        f"min {values[0]:.3f}  median {values[len(values) // 2]:.3f}  max {values[-1]:.3f}"
        if values
        else "-"
    )


print("\nAcross models:")
for task in sorted(RESCORED):
    print(f"  {task:9s} strict  {spread(task + '_strict')}")
    print(f"  {task:9s} lenient {spread(task + '_lenient')}")
    print(f"  {task:9s} format  {spread(task + '_format_ok')}  (share answering 'ANSWER: X')")
print("\nSaved results/capability_scores.csv and results/capability_samples.csv")
