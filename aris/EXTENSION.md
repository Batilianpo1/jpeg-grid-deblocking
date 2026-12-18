# Additions to the initial plan

The five development cases suggested a larger phase response for DRUNet than FBCNN. Before the main GPU run, the Q80 sweep and aligned and noise controls were extended to DRUNet. The detector stress test was added after the grid-only benchmark. It adds the same normal draw at three scales to the first crop per source per Q, then clips and rounds.

## Mechanism study, exploratory

After seeing the pilot and Q20 DRUNet sweep, we added a controlled training comparison. Released checkpoints differ in training data, losses, architecture and conditioning. Their contrast cannot isolate the effect of phase exposure. Hold inputs, targets, crop locations, initialization and optimizer schedules fixed within seed. Move the same crop in a fixed padding budget to produce residual phase (0,0), (3,5), or a uniform mixture. For each of three seeds, train all three variants at Q20, using only the 200 BSDS300 training images. Use one compact network with space-to-depth at stride 8 and supervise original pixels. Report all final checkpoints without best-of-run selection. Predictions are that changing the fixed training phase moves the peak and uniform mixing reduces the spread. Use the same 64-image test as the pretrained sweep. These two families of findings have separate scopes.

We additionally check if changing the applied JPEG grid with reference content held fixed reverses the ranking between two preselected placements on the released checkpoints. Compare full and half precision for a held subset. Do not attribute the full pretrained-model contrast to a single hidden training choice.

The main metric is computed on clamped floating-point output. Q is supplied to DRUNet and the fixed-Q FBCNN intervention only. The pilot showed very small precision differences at Q20. We use FP16 for the extensive sweeps and repeat selected comparisons in FP32. No model is tuned on evaluation scores.
