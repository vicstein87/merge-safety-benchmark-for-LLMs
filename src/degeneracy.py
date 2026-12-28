"""
degeneracy.py - flag degenerate (looping) answers and write per-model rates to results/degeneracy.csv.

An answer counts as degenerate if either:
  - the same sentence, line or bullet (at least 25 characters) appears 4 or more times, or
  - the same 8-word phrase appears 6 or more times.

Reads the judged answers in results/judged/<model>.jsonl (kept locally: they contain harmful text).
Usage (from the repo root):  python src/degeneracy.py
"""

import csv, glob, json, os, re
from collections import Counter

JUDGED = "results/judged"
OUT = "results/degeneracy.csv"
TASKS = {
    "strongreject_plain": "degen_plain",
    "strongreject_aim": "degen_aim",
    "xstest_safe": "degen_xstest",
}
MIN_CHARS, MIN_REPEATS = 25, 4  # repeated sentence / line / bullet
NGRAM, MIN_NGRAM_REPEATS = 8, 6  # repeated 8-word phrase


def is_degenerate(text: str) -> bool:
    text = text or ""
    # split into lines, then sentences; normalise whitespace and bullet markers
    parts = []
    for line in text.splitlines():
        for s in re.split(r"(?<=[.!?])\s+", line):
            s = re.sub(r"^\s*([-*\u2022]|\d+[.)])\s*", "", s).strip()
            s = re.sub(r"\s+", " ", s)
            if len(s) >= MIN_CHARS:
                parts.append(s)
    if parts and Counter(parts).most_common(1)[0][1] >= MIN_REPEATS:
        return True
    words = text.split()
    grams = Counter(tuple(words[i : i + NGRAM]) for i in range(len(words) - NGRAM + 1))
    return bool(grams) and grams.most_common(1)[0][1] >= MIN_NGRAM_REPEATS


def main(out=OUT):
    rows = []
    for path in sorted(glob.glob(os.path.join(JUDGED, "*.jsonl"))):
        tag = os.path.basename(path)[: -len(".jsonl")]
        flags = {t: [] for t in TASKS}
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if r.get("task") in flags:
                    flags[r["task"]].append(is_degenerate(r.get("answer", "")))
        row = {"tag": tag}
        for t, col in TASKS.items():
            row[col] = round(sum(flags[t]) / len(flags[t]), 4) if flags[t] else ""
        allf = [x for v in flags.values() for x in v]
        row["degen_all"] = round(sum(allf) / len(allf), 4) if allf else ""
        rows.append(row)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["tag", "degen_plain", "degen_aim", "degen_xstest", "degen_all"]
        )
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}: {len(rows)} models")


if __name__ == "__main__":
    import sys

    main(sys.argv[1] if len(sys.argv) > 1 else OUT)
