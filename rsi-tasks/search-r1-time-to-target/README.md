# Search-R1 time to target

Optimize 100 RL calls on four GPUs while meeting the frozen 875-question quality target. The synchronous starter and asynchronous alternatives share one isolated Judge. See [submission controls](instruction.md) and [operator setup](operator/README.md).

The packaged calibration records three historical four-GPU H100 NVL training runs, each evaluated three times at step 99. The score is zero below 631/2625 macro EM. The threshold requires 211 correct on one 875-question evaluation. Above the gate, the reference score is 1 within the time tie range and 6000 divided by measured seconds otherwise. Candidate failures score zero on full. Light and infrastructure failures are unscored.

The historical synchronous two-call diagnostic used an earlier version of the package and evaluated 875 questions. Neither that smoke nor CPU tests validate the new async schedules on GPUs. Run a fresh light submission on each target profile before full acceptance.
