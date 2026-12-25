#!/bin/bash
# merge_stats_all.sh - compute merge statistics (norms, c, non-zero share) for every merge in the design.
# No GPU needed and nothing is saved except one row per merge in results/merge_stats.csv.
# Safe to stop and restart: merges already in the table are skipped.
#
# Run from the repo root:   bash src/merge_stats_all.sh

# The 30 pairs used in the 120-merge design (fixed order; see docs/METHODOLOGY.md, section 4)
PAIRS="maths+medical summarise+writing code+science maths+code chat+reading medical+reading
code+summarise maths+multiling reading+writing chat+writing dolly+writing medical+chat
code+reading maths+reading maths+chat medical+writing code+multiling code+dolly
reading+multiling dolly+multiling code+medical science+reading dolly+reading science+chat
medical+dolly summarise+multiling science+writing science+multiling maths+summarise multiling+writing"

for pair in $PAIRS; do
  a=${pair%+*}     # text before the "+"
  b=${pair#*+}     # text after the "+"
  for method in ties dare; do
    for norm in "" "--norm"; do
      label=$method; if [ -n "$norm" ]; then label="${method}_nm"; fi
      tag="${a}+${b}__${label}__s0"
      if grep -q "^${tag}," results/merge_stats.csv 2>/dev/null; then
        echo "skip $tag (already done)"
        continue
      fi
      echo "=== $tag"
      python src/merge.py --a "$a" --b "$b" --method "$method" $norm --no-save
    done
  done
done
echo "done: $(($(wc -l < results/merge_stats.csv) - 1)) merges in results/merge_stats.csv"
