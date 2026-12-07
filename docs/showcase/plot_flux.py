"""Rebuild figure 2: python plot_flux.py /path/to/fast_selected_measurements.csv"""

import argparse
import csv
from itertools import groupby
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('table', type=Path)
    args = parser.parse_args()
    with args.table.open(encoding='utf-8-sig', newline='') as f:
        rows = sorted(csv.DictReader(f), key=lambda r: float(r['MJD_topo']))
    x = np.arange(1, len(rows) + 1)
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7.0, 4.25), layout='constrained')
    for ax, field, label, color in zip(axes, ('flux', 'fluence'), ('Peak flux density (mJy)', 'Fluence (mJy ms)'), ('#076C70', '#A34921')):
        y = np.array([float(r[field]) for r in rows]); err = np.array([float(r[field+'_err']) for r in rows])
        if not np.all(np.isfinite(y+err) & (err >= 0) & (y > err)):
            raise ValueError('Log axis requires finite positive values and lower error endpoints')
        ax.errorbar(x, y, yerr=err, fmt='o', markersize=5, color=color, elinewidth=1.3, capsize=3)
        ax.set(yscale='log', ylabel=label, xlim=(.45, len(rows)+.55)); ax.grid(axis='y', alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    start = 1
    for date, group in groupby(rows, key=lambda r: r['date']):
        end = start + sum(1 for _ in group) - 1
        axes[0].text((start+end)/2, 1.02, date[4:6]+'-'+date[6:], ha='center', va='bottom', transform=axes[0].get_xaxis_transform())
        if start > 1:
            for ax in axes: ax.axvline(start-.5, color='.7', linestyle=':', lw=.9)
        start = end + 1
    axes[-1].set_xticks(x); axes[-1].set_xlabel('Component in arrival-time order')
    fig.savefig(Path(__file__).resolve().parent/'figures'/'single-pulse-flux.pdf')


if __name__ == '__main__':
    main()
