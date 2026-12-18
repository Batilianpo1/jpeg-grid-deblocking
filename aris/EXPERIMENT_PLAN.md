# Experiment plan

Design recorded before running restoration on LIVE1/BSD68. This is an internal plan, not an external preregistration. The preliminary grid detector check used Classic5 only (160-pixel central crops, each phase, Q 10/20/40/80/90/95). The global AC detector was selected there. The network pilot is also isolated from the test sets.

## Claims and failure criteria

1. A physically indexed alignment preference for frozen deblockers. Measure the advantage of true phase over the mean of counterfactual placements on identical pixels and count exact phase wins. Permuting crop labels should disrupt this advantage. Generic shift variance alone is insufficient. If the argmax does not track phase, report the discrepancy.
2. A blind, one-forward-pass realignment can improve restoration. Primary comparison is blind FBCNN with estimated vs centered equal-budget padding at Q20 on each test set. Require positive image-level paired 95% intervals to describe a reliable increase. Compare native no-pad, keep all other qualities and report losses. Grid detection accuracy is a separate diagnostic.

## Execution order and evidence

- Record SHA-256 for public PNG/BMP inputs and each network. Use author inference definitions, evaluations only. Lossless reference file is the source before the experimental round trip. No guarantee about earlier processing of benchmark files.
- Main. Grayscale LIVE1 (29) and BSD68 (68), 192-square crops near the four positions in {0.3,0.7} squared of the legal range, 4 per image, deterministic permutations of 64 phase labels within each dataset. JPEG full image once at each Q in 10,20,40,80,95. Compare nominal, estimated, true and deliberately wrong placement, plus a four-forward ensemble and unpadded model. Report PSNR, SSIM, and a 32-pixel interior PSNR check. Analyze uncertainty using paired scene means, 10,000 bootstrap draws. Add the cost of the detector and padding to inference.
- Diagnostic. Select 64 different BSD68 sources by fixed seed, one centered crop per source, one source per true phase. Sweep all 64 placements at Q20. Compare FBCNN, fixed-Q FBCNN, JPEG DRUNet with supplied Q and blind DnCNN-3. Compare known phase to test-target oracle and uniform placement. Test matching via label permutations. Repeat at high Q for the main blind network. Log blind Q estimates.
- Controls. Include plain no-pad inference, reassign eight pixels of padding without changing phase, compare equal padding budget, use aligned controls, test a released FBCNN trained for double JPEG separately if available. Do not claim perfect isolation of outer boundaries. In particular, the FBCNN quality head sees global averages.
- Visual examples. Show decoded pixels and ground truth at the same coordinates. Keep qualitative selection separate from quantitative averages. Preserve every numeric row and all source/crop coordinates in the code archive.

## Computational scope

One local 6 GB GPU. Use fixed checkpoints, one deterministic evaluation per condition, no model selection by test PSNR, and pilot throughput to choose the batch/precision. No training seeds. Other stress tests are exploratory and labeled as such. This course study does not evaluate cameras, color codecs or arbitrary recompression chains.
