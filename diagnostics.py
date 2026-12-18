"""Post hoc checks on archived full-crop scores using the standard library only."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent
PHASES = [(y, x) for y in range(8) for x in range(8)]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def phase(r, prefix):
    return int(r[prefix + "y"]), int(r[prefix + "x"])


def pad(t):
    return 4 + (t + 4) % 8


def profiles(matrix, omit_alignment):
    """For a given support, re-center each crop before leaving out any images."""
    centered = {}
    for p, row in matrix.items():
        kept = [a for a in PHASES if not omit_alignment or a != p]
        mu = fmean(row[a] for a in kept)
        centered[p] = [(a, ((a[0]-p[0]) % 8, (a[1]-p[1]) % 8), row[a] - mu)
                       for a in kept]

    def errors(coordinate):
        # The dataset maps every p to one distinct image, so excluding p
        # removes all placements of the held-out image.
        cells = defaultdict(dict)
        for p, values in centered.items():
            for entry in values:
                cells[entry[coordinate]][p] = entry[2]
        sse = {}
        for p, values in centered.items():
            differences = []
            for entry in values:
                others = [v for image, v in cells[entry[coordinate]].items() if image != p]
                expected = 62 if omit_alignment and coordinate == 0 else 63
                require(len(others) == expected, "Incorrect leave-one-image-out support")
                differences.append((entry[2] - fmean(others)) ** 2)
            sse[p] = math.fsum(differences)
        return sse

    total = math.fsum(value**2 for row in centered.values() for _, _, value in row)
    absolute = errors(0)
    relative = errors(1)
    return (1 - math.fsum(absolute.values()) / total,
            1 - math.fsum(relative.values()) / total,
            sum(relative[p] < absolute[p] for p in PHASES))


def measure(root, quality):
    rows = read(root / f"sweep_dr_{quality}.csv")
    meta = [r for r in read(root / "sweep_grid.csv") if int(r["q"]) == quality]
    by_phase = {phase(r, "p"): r for r in meta}
    require(len(rows) == 4096 and len(meta) == 64 and sorted(by_phase) == PHASES,
            "Unexpected sweep dimensions")
    require(len({r["image"] for r in meta}) == 64, "Repeated source image")
    matrix = {p: {} for p in PHASES}
    for r in rows:
        p, a = phase(r, "p"), phase(r, "a")
        require(p == (int(r["y"]) % 8, int(r["x"]) % 8), "Incorrect phase")
        require(all(r[k] == by_phase[p][k] for k in ("q", "image", "y", "x")), "Mismatch")
        require(a in matrix and a not in matrix[p], "Missing or duplicate coordinate")
        matrix[p][a] = float(r["psnr"])
    require(all(len(row) == 64 for row in matrix.values()), "Incomplete sweep")
    absolute, relative, better = profiles(matrix, False)
    off_abs, off_rel, off_better = profiles(matrix, True)
    swaps, gaps, changed = [], [], []
    for p, row in matrix.items():
        # Width 4 would require leading width 12 after swapping. The centered
        # position is unchanged. All other swaps are distinct measured inputs.
        if 4 not in p and p != (0, 0):
            alt = tuple((-t) % 8 for t in p)
            require(all(pad(t) + pad(s) == 16 for t, s in zip(p, alt)), "Not a swap")
            swaps.append(row[p] - row[alt])
        dct, clip = phase(by_phase[p], "dct"), phase(by_phase[p], "clip")
        gaps.append(row[dct] - row[clip])
        if dct != clip:
            changed.append((gaps[-1], row[clip] - row[0, 0]))
    require(len(swaps) == 48, "Incomplete width-swap subset")
    return dict(q=quality, absolute_R2=absolute, relative_R2=relative, lower_relative_sse=better,
                wrong_only_absolute_R2=off_abs, wrong_only_relative_R2=off_rel,
                wrong_only_lower_relative_sse=off_better, swap_n=len(swaps),
                swap_gain=fmean(swaps), swap_wins=sum(v > 0 for v in swaps),
                dct_minus_clip=fmean(gaps), disagreements=len(changed),
                gain_on_disagreements=fmean(v for v, _ in changed) if changed else "",
                clip_beats_center_on_disagreements=sum(v > 0 for _, v in changed))


def build(root, dest):
    result = [measure(Path(root), q) for q in (20, 80)]
    Path(dest).mkdir(parents=True, exist_ok=True)
    with (Path(dest) / "diagnostics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    return result


def verify(repo):
    recorded = read(repo / "analysis" / "diagnostics.csv")
    require([x["q"] for x in recorded] == ["20", "80"], "Missing diagnostic row")
    for row in recorded:
        actual = measure(repo / "results", int(row["q"]))
        require(row.keys() == actual.keys(), "Unexpected diagnostic fields")
        for key, value in actual.items():
            if isinstance(value, float):
                ok = math.isclose(float(row[key]), value, rel_tol=1e-10, abs_tol=1e-10)
            else:
                ok = row[key] == str(value)
            require(ok, f"Diagnostic disagreement at Q{row['q']} for {key}")
        print(f"Q{row['q']} LOIO R2 absolute {actual['absolute_R2']:.3f}, "
              f"relative {actual['relative_R2']:.3f}, relative without peak "
              f"{actual['wrong_only_relative_R2']:.3f}, swap gain {actual['swap_gain']:.3f} dB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "analysis")
    opts = parser.parse_args()
    build(opts.results, opts.out)
