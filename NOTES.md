28 Nov: training on Colab T4 (fp16, grad checkpointing). maths trained with batch 2x8; OOM warning at step 110 (recovered).
Remaining experts switched to batch 1x16 (same effective batch 16) + expandable_segments.
