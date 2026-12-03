28 Nov: training on Colab T4 (fp16, grad checkpointing). maths trained with batch 2x8; OOM warning at step 110 (recovered).
Remaining experts switched to batch 1x16 (same effective batch 16) + expandable_segments.
3 Dec: merge.py --check (maths, code; layer 0 down_proj, CPU): TIES(tau,tau) vs trim(tau) max diff 0.00e+00; rank(tau_maths) = 16;
DARE mean vs plain average, relative error 2.993 / 0.948 / 0.474 at 1 / 10 / 40 seeds (theory: sqrt(p/(1-p)) = 3 for one draw, shrinking like 1/sqrt(n)). All pass.
mergekit comparison not done (future work).
