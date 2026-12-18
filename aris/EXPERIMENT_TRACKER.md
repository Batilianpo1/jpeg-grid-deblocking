# Experiment tracker and scope amendment

## Completed on 2026-12-18

| Block | Scope | Evidence |
|---|---|---|
| Reference and coordinate checks | 102 SHA-256 matched benchmark files, four checkpoint digests | datasets.json, prepare.py, test_grid.py |
| Grid detector development | 5 sources, 64 phases, 6 qualities | results/development_grid.csv |
| Grid detector evaluation | 29 LIVE1 and 68 BSD68 sources, four crops and five qualities | results/main_grid.csv |
| Aligned detector controls | 97 centered crops, five qualities | results/control_grid.csv |
| Development pilot | 5 paired crops at Q20, 5 model settings, FP16 and FP32 | results/pilot_*.csv |
| Restoration response | DRUNet JPEG, 64 BSD68 images, Q20 and Q80, 64 placements each | results/sweep_dr_*.csv, results/sweep_grid.csv and results/runtime.jsonl |
| Post hoc analysis | Alignment, interior scores, replay of input-only phase rules, spatial error, paired uncertainty | analyze.py and analysis/ |
| Revision after review | Absolute versus relative prediction, removal of the aligned peak, swapped widths, detector disagreements on the same full-crop scores | diagnostics.py and analysis/diagnostics.csv |

## Stopped and excluded

The initial plan was broader. A local hardware interruption stopped inference during the four-crop Q10 pass. No partial file was used. There is no complete native no-pad, ensemble, same-phase transfer, noisy-image, runtime or separate training comparison. The planned multi-model evaluation remains a development pilot only. No further model calls were made after the second interruption. The measured DRUNet sweeps and grid benchmarks stand on their own. Their use as the focus of this paper is exploratory. The initial primary FBCNN hypothesis was not tested at benchmark scale. No unrun condition supplies a number to the paper.

The packaged sweep.py extracts the completed sweep path from the original multi-suite runner. Placement order, images, forward pass, metric and recorded schema are preserved. The command-line interface is limited to measured conditions, requires an explicit device and defaults to a batch of one for a new run. The original measured run used batch 8. Original CSV files were copied byte for byte. Repeating the static analysis does not require model inference.
