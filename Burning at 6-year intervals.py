# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import optimize as op
from scipy.signal import find_peaks
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

mpl.rcParams["font.family"] = "DejaVu Serif"
mpl.rcParams["font.size"] = 9

DATA_SUBDIR = "data3"

INPUT_DIR = Path("/data") / "Gaussian fitting of stand vertical structure" / DATA_SUBDIR
OUTPUT_DIR = Path("/results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

all_y3 = []
all_x = []
all_H_max = []


def gaussian(x, p, a1, b1, c1, a2, b2, c2):
    return (
        p * a1 * np.exp(-((x - b1) / c1) ** 2)
        + (1 - p) * a2 * np.exp(-((x - b2) / c2) ** 2)
    )


csv_files = sorted(INPUT_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError(f"No CSV files found in: {INPUT_DIR}")

for file_path in csv_files:
    data = pd.read_csv(file_path)

    if "H" not in data.columns or "cover" not in data.columns:
        print(f"Skipping {file_path.name}: missing 'H' or 'cover' column")
        continue

    cover_mask = data["cover"] < 0.05
    if cover_mask.any():
        start_idx = cover_mask.idxmax()
        if data.loc[start_idx, "cover"] < 0.05:
            data = data.loc[start_idx:].reset_index(drop=True)
            print(
                f"Loading {file_path.name} from row {start_idx + 1}, "
                f"initial cover = {data['cover'].iloc[0]}"
            )

    x = data["H"].values
    y = data["cover"].values
    h_max = data["H"].max()

    all_H_max.append(h_max)

    try:
        params, _ = op.curve_fit(
            gaussian,
            x,
            y,
            p0=(0.2, 0.007, 10.18, 3.005, 0.06, 12.13, 3.12),
            bounds=([0, 0, 0, 0, 0, 0, 0], [1, 1, 30, 20, 1, 30, 20]),
        )
        y3 = gaussian(x, *params)
        all_y3.append(y3)
        all_x.append(x)
    except RuntimeError:
        print(f"Fit failed for {file_path.name}, skipped")
        continue

if not all_y3:
    raise RuntimeError("No curves were successfully fitted.")

fig, ax = plt.subplots(figsize=(2.76, 2.76))

norm = plt.Normalize(min(all_H_max), max(all_H_max))
colormap = plt.get_cmap("jet")

for i in range(len(all_y3)):
    color = colormap(norm(all_H_max[i]))
    if i == 0:
        ax.plot(
            all_y3[i],
            all_x[i],
            color=color,
            alpha=0.4,
            linewidth=0.4,
            label="Sample plots",
        )
    else:
        ax.plot(
            all_y3[i],
            all_x[i],
            color=color,
            alpha=0.4,
            linewidth=0.4,
        )

sm = plt.cm.ScalarMappable(cmap=colormap, norm=norm)
sm.set_array([])
plt.colorbar(sm, ax=ax)

height_grid = np.linspace(0.1, 15.5, 200)
interp_curves = []

for i in range(len(all_y3)):
    interp = np.interp(height_grid, all_x[i], all_y3[i])
    interp_curves.append(interp)

ensemble_mean = np.mean(interp_curves, axis=0)
ensemble_std = np.std(interp_curves, axis=0)

ax.plot(
    ensemble_mean,
    height_grid,
    color="#4A6FA5",
    linewidth=2.5,
    label="Ensemble mean",
)

ax.fill_betweenx(
    height_grid,
    ensemble_mean - ensemble_std,
    ensemble_mean + ensemble_std,
    color="yellow",
    alpha=0.15,
    edgecolor="none",
)

max_idx = np.argmax(ensemble_mean)
max_h = height_grid[max_idx]

ax.axhline(
    max_h,
    color="#4A4A4A",
    linestyle="--",
    linewidth=1.5,
    label=f"Height: {max_h:.1f} m",
)

peaks, _ = find_peaks(ensemble_mean)
valid_peaks = [p for p in peaks if height_grid[p] >= 3]

for peak_idx in valid_peaks:
    peak_h = height_grid[peak_idx]
    ax.axhline(peak_h, color="#4A4A4A", linestyle="--", linewidth=1.5)

    # add peak height label near the right side
    ax.text(
        x=ax.get_xlim()[1],   # right boundary of x-axis
        y=peak_h,             # same height as the dashed line
        s=f"{peak_h:.1f} m",  # label text
        va="bottom",          # text appears slightly above the line
        ha="right",           # align text to the right boundary
        fontsize=8,
        color="#4A4A4A",
        bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=1.5)
    )

ax.set_xlabel("Cover Density", fontsize=9)
ax.set_ylabel("Tree Height (m)", fontsize=9)
ax.set_title("Forest Vertical Structure", fontsize=10)

ax.grid(True, linestyle="-", color="#F0F0F0", alpha=0.7)
ax.tick_params(axis="x", labelsize=9)
ax.tick_params(axis="y", labelsize=9)

img_path = OUTPUT_DIR / "burning_6year_intervals_ensemble_plot.jpg"
pdf_path = OUTPUT_DIR / "burning_6year_intervals_ensemble_plot.pdf"

plt.tight_layout()
plt.savefig(img_path, dpi=600, bbox_inches="tight")
plt.savefig(pdf_path, dpi=600, bbox_inches="tight", format="pdf")
plt.close(fig)

print(f"Saved JPG to: {img_path}")
print(f"Saved PDF to: {pdf_path}")