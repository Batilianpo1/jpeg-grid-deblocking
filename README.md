# Recovering the JPEG Grid After Cropping

**A 64-Phase Study of DRUNet Deblocking**  
Companion code, recorded scores and reproducibility notes for an exploratory ARIS course paper.

A decoded grayscale crop can begin partway through an 8 × 8 JPEG block. We move the same pixels within a fixed padding budget, keep the score region unchanged, and ask which placement maximizes restoration PSNR. A released JPEG DRUNet is given the true quality factor. Only the grid origin needs to be recovered.

![PSNR loss at each row and column error for Q20 and Q80, in dB](assets/phase-loss.png)

Each panel shows the mean loss from using an incorrect grid phase. The outlined center has zero relative offset. Both panels use the same scale.

| Full crop | JPEG | Centered pad | Grid aligned | Paired gain in dB | Image-pair bootstrap interval |
|---|---:|---:|---:|---:|---:|
| Q20 | 28.368 | 29.648 | 30.215 | +0.567 | [0.483, 0.656] |
| Q80 | 35.178 | 36.779 | 37.204 | +0.426 | [0.388, 0.464] |

Grid alignment is the unique best of 64 placements for every one of 64 BSD68 crops at both qualities. In each comparison with centered padding there are 63 improvements and one identical placement. The main detector study covers 1,940 crop–quality cases drawn from 97 reference images. The smaller Classic5 pilot is separate.

The revised paper asks how much of the within-image response can be predicted on a held-out crop. A 64-cell table indexed by absolute padding position scores −0.026 and −0.030 in leave-one-image-out R² at Q20 and Q80. Using relative JPEG offset instead gives 0.702 and 0.887. After excluding each aligned placement and centering the other 63 scores again, the relative model still gives 0.673 and 0.865. These post hoc comparisons use known grid coordinates. All candidates receive the same amount of padding. There is no comparison with direct unpadded inference.

At Q80 the DCT and clipped edge estimates differ on five crops. DCT gains 0.018 dB over clipping across all 64 crops and 0.236 dB on the five disagreements. The disagreement subset requires both decisions. The study does not evaluate a system for choosing between the two detectors.

## Fast offline check

From this folder, run `python verify.py` in a Python 3.12 terminal. This uses only the standard library. It does not download data, import PyTorch or use an accelerator. It verifies the measured-file digests, pairing, coverage, maxima, gains and main detector counts. The numeric results are also readable directly in [analysis](analysis) and [results](results).

## Rebuild the analysis, six LaTeX tables and four figures

Use an isolated Python environment. Only NumPy and Matplotlib are needed for this path. No model inference is involved.

```sh
python -m pip install -r requirements.txt
python analyze.py
python tables.py
python figures.py
```

The first command requires access to a Python package index if packages are absent. The scripts themselves work offline. The analysis reads the archived raw CSVs. Table bodies are written to `tables/`, and vector graphics to `figures/`. The private LaTeX project uses these same table bodies and places the graphics under `figs/`. No author identifiers are required in this repository.

## What was measured

| Path | Contents |
|---|---|
| [results/sweep_dr_20.csv](results/sweep_dr_20.csv) and [Q80](results/sweep_dr_80.csv) | Two 64 × 64 DRUNet score matrices in long form |
| [results/sweep_grid.csv](results/sweep_grid.csv) | Exact crops, input PSNR and detector outputs used in the replay |
| [results/main_grid.csv](results/main_grid.csv) | Four crops per image at five qualities on BSD68 and LIVE1 |
| [results/control_grid.csv](results/control_grid.csv) | One grid-aligned crop per image and quality |
| [results/development_grid.csv](results/development_grid.csv) | Classic5 development check at six qualities |
| `results/pilot_*.csv` | Paired FP16/FP32 observations for five configurations on five images |
| [analysis/comparisons.csv](analysis/comparisons.csv) | Paired differences and image-level intervals |
| [analysis/selection.csv](analysis/selection.csv), [axis_cases.csv](analysis/axis_cases.csv) | Detector choices and the consequences of mistakes |
| [analysis/structure.csv](analysis/structure.csv) | Leave-one-image-out prediction of the centered profiles |
| [analysis/diagnostics.csv](analysis/diagnostics.csv) | Absolute positions, relative profiles with and without the aligned peak, swapped widths, and DCT versus clipping |
| [diagnostics.py](diagnostics.py) | Standard-library calculation of the added comparisons, also called by analyze.py and verify.py |
| [aris/REVISION.md](aris/REVISION.md) | Scope of the two-round review and the post hoc changes |
| [aris/WORKFLOW.md](aris/WORKFLOW.md) | ARIS version, decision log, checks and scope changes |

The original plan included more models, direct inference without padding, perturbations and training comparisons. A local hardware interruption stopped those runs. The paper uses only complete runs. Read the [experiment tracker](aris/EXPERIMENT_TRACKER.md) before interpreting present or absent results.

## Reproduction from images on a separate suitable host

The [reproduction notes](REPRODUCE.md) specify the exact checkpoint, dependency versions, data hashes and settings. Full inference is compute-intensive. For reviewing this repository, the offline path above is sufficient. No experiment starts automatically and no credentials are needed.

## Attribution

The study follows [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep/tree/cc50a8d9471dc39dbda1c6487ffcb65deeda3e96). The detector adapts the per-block AC count in [ZERO](https://www.ipol.im/pub/art/2021/390/). Model sources and licenses are recorded in [THIRD_PARTY.md](THIRD_PARTY.md). No dataset images or third-party pretrained weights are redistributed.
