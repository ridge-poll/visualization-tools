"""
Plot independent recordings from a single CSV.

Example CSV:
aCSF,aCSF + 2APB
2,1
2,0
3,0
4,0
,0

Usage:
    python unpaired_analysis.py --csv data.csv
"""

import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot SD counts from independent recordings."
    )
    parser.add_argument("--csv", required=True, help="Path to the CSV.")
    parser.add_argument(
        "--ylabel", default="Number of SDs", help="Y-axis label."
    )
    parser.add_argument(
        "--title", default="SD Counts", help="Plot title."
    )
    return parser.parse_args()


def plot_counts(df, ylabel, title):
    colors = [
        "tab:blue", "tab:orange", "tab:green",
        "tab:red", "tab:purple", "tab:brown"
    ]
    rng = np.random.default_rng(0)

    fig, ax = plt.subplots(figsize=(4, 4))

    for i, condition in enumerate(df.columns):
        # Blank cells are missing recordings; zeros remain valid data.
        raw = df[condition].replace(r"^\s*$", np.nan, regex=True)
        numeric = pd.to_numeric(raw, errors="coerce")

        invalid = raw.notna() & numeric.isna()
        if invalid.any():
            raise ValueError(
                f"Non-numeric values in column {condition!r}: "
                f"{raw[invalid].tolist()}"
            )

        values = numeric.dropna().to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite values in column {condition!r}.")

        if len(values) == 0:
            continue

        color = colors[i % len(colors)]
        mean = np.mean(values)
        sem = (
            np.std(values, ddof=1) / np.sqrt(len(values))
            if len(values) > 1 else np.nan
        )

        ax.bar(
            i, mean, width=0.4, color=color, alpha=0.25,
            edgecolor=color, linewidth=2
        )

        if np.isfinite(sem):
            ax.errorbar(
                i, mean, yerr=sem, fmt="none",
                capsize=5, color="black"
            )

        offsets = rng.uniform(-0.1, 0.1, size=len(values))
        ax.scatter(
            i + offsets, values, color=color, s=40, zorder=3
        )

        print(
            f"{condition}: n={len(values)}, "
            f"mean={mean:.3g}, SEM={sem:.3g}"
        )

    ax.set_xticks(range(len(df.columns)))
    ax.set_xticklabels(df.columns)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Leave space so dots at zero are fully visible.
    ax.set_ylim(bottom=-0.2)

    fig.tight_layout()
    plt.show()


def main():
    args = parse_args()
    df = pd.read_csv(args.csv)
    df.columns = df.columns.str.strip()
    plot_counts(df, args.ylabel, args.title)


if __name__ == "__main__":
    main()