# Experiment rules

Goal: raise out-of-sample macro F0.5 on train/India val, half B (the number layer L4 reports).

1. **One hypothesis per experiment.** Write it before the run: what changes, why it
   should help, and which error bucket (wrong merge / decision miss / retrieval miss)
   it targets. Every hypothesis must name its prediction, so a result can refute it.
2. **Same protocol for every run.** Same 25,000 searched val S1 and the same md5 half
   split. Fit on half A, tune the decision grid and score on half B. Nothing is tuned on
   the half it is scored on.
3. **Noise floor.** The baseline is re-run with 2 extra seeds (model seed, same split).
   A change counts as a gain only if it beats the incumbent by more than
   max(0.002, 2 × the seed spread). Anything smaller is "no effect". It is logged and
   not adopted.
4. **Keep or revert.** A gain is adopted and becomes the new incumbent, and later
   experiments stack on it. A loss or no effect is reverted.
5. **No test leakage.** Test labels do not exist, and nothing reads test outputs to
   choose a setting.
6. **Cost counts.** A change that adds more than 2× to the test-time cost of Stage 3
   needs a gain of at least 0.005.
7. **Log everything**, including failures, in `experiments/LOG.md`: hypothesis,
   change, result, delta, decision.
8. **Stop** after 3 consecutive no-effect/loss rounds on a bucket. Move on to the next
   bucket, or stop entirely when every bucket is exhausted.
9. **Promote at the end.** Adopted changes go into `src/` and `configs/`. Then the
   real `--stage 3 --split train` is rerun, and `--evaluate L3,L4` has to reproduce the
   harness number within the noise floor.
10. **Branch discipline.** All experiment work happens on the `experiments` branch.
    It is merged into `main` only when rule 9's promoted score beats the baseline
    (0.9117) by more than the noise floor. No progress means no merge; the branch
    stays as a record.
