# Reproduction guide

## Check the paper without a model

1. Use Python 3.12. From the repository root, run `python verify.py`. This reads CSVs and JSON, normalizes line endings for file hashes, and recomputes the key comparisons with the standard library.
2. For the full offline analysis, install `requirements.txt` in a separate environment and run `python analyze.py`, `python tables.py`, `python figures.py`. No image or network access is used by these scripts. Alternatively, pass `--out` to each script and point the last two at the first output using `--analysis`.
3. The figures use numerical tables and a schematic. No restored photos were archived. Detector choices are evaluated by looking up the measured scores for their predicted placements.
4. For the new analyses alone run `python diagnostics.py --out checked`. This reads the two full-crop sweep files and `sweep_grid.csv` with the standard library. Compare `checked/diagnostics.csv` with `analysis/diagnostics.csv`. The complete analysis also calls this module and checks the relative R² against an independent vectorized calculation.

## Revised comparisons

Each R² in Table 3 describes deviations from each crop's mean PSNR. The baseline predicts zero deviation. There is one source image per true phase. For each held-out image, average the other images' centered scores in each coordinate cell. Use either the absolute padding placement or the relative offset with the known crop phase subtracted modulo eight. Relative and absolute predictors each have 64 cells for the full comparison.

The off-peak analysis first removes the aligned placement from *each* image, then recomputes all image means using the 63 remaining scores. Each held-out relative offset is supported by 63 training crops. An absolute position has 62 training crops because its aligned example was removed. The paper reports the off-peak relative R². The CSV includes both predictors and image-level counts for transparency.

The width-swap control exchanges the top and bottom widths and the left and right widths. It excludes 15 crops with a leading width of four on either axis because a leading width of twelve was never measured. It also excludes the unchanged centered crop. The remaining 48 differences compare equal degrees of asymmetry, with possibly different reflected context. The full-sweep maximum already implies a win on each of the 48 images.

The DCT versus clipping comparison uses the paired difference on all crops, then conditions on distinct detector predictions. The conditional Q20 value is blank because there are no disagreements. The five Q80 disagreements are a descriptive subset. They are not an additional independent sample.

## Fields and comparisons

- Coordinates are zero-based (row, column). The origin in the image is (y, x), with residue (py, px). Placement (ay, ax) means the residues of the leading pads. A component t pads by 4 + ((t + 4) mod 8) on the leading edge and by the complement to 16 on the other.
- `psnr` scores the 192-square observed crop after removing pads. `p32` additionally removes 32 pixels per side. `jpeg`, `jpeg32` and `jssim` describe the decoded input. The stored SSIM is not an output metric. Model scores are means of image PSNR, not PSNR of pooled errors.
- `rawy/rawx`, `clipy/clipx` and `dcty/dctx` are the raw-edge, clipped-edge and DCT predictions. `dy/dx` in the raw network tables record DCT predictions. In the derived landscape file, `dy/dx` denote relative placement errors, namely (a − p) mod 8.
- A sweep row such as r35 means residue (3,5). The label-based choice uses a = p. Center uses a = (0,0). A true tie with center occurs on the one scene assigned (0,0). The absolute best fixed placement and the per-image maximum are retrospective references computed from targets. Uniform is the expected score of random placement, not PSNR of an image ensemble.
- The 64 source crops are paired across Q20 and Q80. Bootstrap intervals resample these 64 pairs 10,000 times with seed 7727. Every placement stays with its source. No permutation p-value is reported.
- `analysis/structure.csv` uses leave-one-image-out prediction of mean-centered response shapes. Distances use wrapped residues. `axis_cases.csv` groups detector decisions by zero, one or two incorrect coordinates. `analysis/pairs_80.csv` can be used to inspect the two examples in the paper.
- The Classic5 pilot uses phases (1,3), (3,5), (5,0), (6,7) and (4,4) in sorted filename order. All detector development, control, test, and sweep locations are defined in `protocol.py` and `detect.py`.

## Optional regeneration from source images

Only for a separate stable research environment. This section is unnecessary for checking the supplied measurements. Full inference is demanding and is not recommended on a machine with recent driver faults. None of these commands is run by the offline path.

The original environment used Python 3.12.16, OpenCV 4.11.0, NumPy 2.2.6, SciPy 1.15.3, PyTorch 2.7.1+cu128, cuDNN 9.7.1 and an RTX 3060 Laptop GPU. Model checkpoints and dataset archives need network access on the first run. The data loader checks the hash of every extracted image against `datasets.json` and checks the four weight files listed in `prepare.py`. The CSVs distributed here remain in `results/`. A fresh run writes into `runs/`.

```sh
python -m pip install -r requirements-experiments.txt
python -m unittest -v test_grid
python prepare.py --models
python detect.py --out runs
```

The empty model list downloads the test data only. For the network phase on an appropriate host, install the matching PyTorch build following [PyTorch's installation guidance](https://pytorch.org/get-started/previous-versions/). The recorded experiments used the following settings. All weights are loaded with weights-only deserialization and strict key matching.

```sh
python prepare.py
python prepare.py --offline
python pilot.py --device cuda --out runs
python sweep.py --device cuda --precision fp16 --batch 8 --out runs
python analyze.py --results runs --out rebuilt
python tables.py --analysis rebuilt --out rebuilt-tables
python figures.py --analysis rebuilt --out rebuilt-figures
```

Only the optional neural-network programs import PyTorch. The CUDA run is required for the pilot precision comparison. A CPU FP32 sweep can be used separately with `--device cpu --precision fp32 --batch 1`. GPU, library and precision differences can affect low-order digits. The packaged CPU thread limit is one. Runtime logs document original run wall time and are not a latency benchmark. The hashes in `measurements.sha256.json` apply only to the original tables.

## Reference data

This is a controlled encode/decode experiment on benchmark files whose earlier processing is unknown. It does not establish that pretraining data, JPEG histories or image content are independent across collections. DRUNet is supplied the true encoder quality. No test image is used to train a network.
