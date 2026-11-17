"""
Batch Light-Activation-Normalized SD Analysis
==============================================

Runs the halo_analysis pipeline (via sd_functions.py) on every events CSV
in a folder, using the one file with "intervals" in its name as the shared
intervals file. Saves all figures and summary sheets into one output folder:

    halo_{species}_output{YYMMDD-HHMM}/
        figs/   {species}_{name}_rate.png, {species}_{name}_timeto.png
        csvs/   {species}_{name}_sheet.csv
        power/  {species}_{name}_power.png, {species}_{name}_power.csv

Results are held in memory while the analysis runs, then written out only
if you pick a save location when it finishes (or pass --save_path).

Usage (interactive, shows a folder picker, then a save prompt at the end):
    python batch_halo.py

Usage (no dialogs; --save_path is a PARENT folder, the halo_... folder is auto-named inside it):
    python batch_halo.py --data_path /path/to/fish_spreadsheet_csv --save_path /path/to/parent_folder

"""

import argparse
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures only, never open windows
import matplotlib.pyplot as plt
import numpy as np

from sd_functions import (
    build_summary,
    get_condition_order,
    print_metric_summary,
    PLOT_PANEL_SPECS,
    SUMMARY_CSV_COLS,
    _plot_panel,
)
from power_analysis import (
    METRICS as POWER_METRICS,
    analyze_metric,
    build_display_table,
    plot_results_table,
    print_report,
)

# power_analysis calls plt.show(), which does nothing under the Agg backend.
warnings.filterwarnings("ignore", message=".*non-interactive.*")

# Long names -> short names used in output filenames. Everything else is kept as is.
NAME_MAP = {"bumetanide": "bum", "mannitol": "man"}

# Figure suffix for each plotted metric.
FIG_SUFFIX = {"SDs_Per_Activation": "rate", "Time_To_First_SD": "timeto"}


def parse_args():
    parser = argparse.ArgumentParser(description="Batch light-activation-normalized SD analysis.")
    parser.add_argument("--data_path", help="Folder containing the CSVs. Skips the folder picker.")
    parser.add_argument("--save_path", help="Parent folder to create the output folder in. Skips the save prompt.")
    parser.add_argument("--species", help="Filename prefix (e.g. fish, mice). Inferred from the data folder name if omitted.")
    parser.add_argument("--wilcoxon", action="store_true",
                        help="Use Wilcoxon signed-rank test instead of paired t-test.")
    parser.add_argument("--post-light-window", type=float, default=30,
                        help="Seconds after light turns off to still classify an SD as induced.")
    parser.add_argument("--sd-filter", choices=["induced", "spontaneous", "all"], default="induced",
                        help="Which SDs feed the metrics: induced, spontaneous, or all.")
    parser.add_argument("--alpha", type=float, default=0.05, help="Significance level for the power analysis.")
    parser.add_argument("--power-targets", type=float, nargs="+", default=[0.8],
                        help="Target power level(s) to solve N for, e.g. --power-targets 0.8 0.9")
    parser.add_argument("--max-n", type=int, default=100,
                        help="Upper bound on N pairs when solving for required sample size.")
    return parser.parse_args()


def ask_directory(title):
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    path = filedialog.askdirectory(title=title)
    root.destroy()
    return path


def ask_save_folder(default_name):
    """Save-style dialog (same as save_summary_csv uses) so you can pick the
    location and type the folder name. The returned path becomes the output folder."""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    path = filedialog.asksaveasfilename(
        title="Save output folder as",
        initialfile=default_name,
    )
    root.destroy()
    return path


def infer_species(data_dir):
    text = str(data_dir).lower()
    name = data_dir.name.lower()
    for candidate in (name, text):
        if "mice" in candidate or "mouse" in candidate:
            return "mice"
        if "fish" in candidate:
            return "fish"
    print("WARNING: could not infer species from the folder name; defaulting to 'fish'. "
          "Use --species to set it.")
    return "fish"


def short_name(csv_path):
    """'kcc2-Table 1.csv' -> 'kcc2', 'bumetanide-Table 1.csv' -> 'bum'."""
    stem = csv_path.stem.split("-Table")[0].strip()
    return NAME_MAP.get(stem.lower(), stem)


def find_files(data_dir):
    csvs = sorted(p for p in data_dir.glob("*.csv") if not p.name.startswith("."))
    intervals = [p for p in csvs if "intervals" in p.name.lower()]
    if not intervals:
        raise SystemExit(f"No file with 'intervals' in its name found in {data_dir}")
    if len(intervals) > 1:
        print(f"WARNING: multiple intervals files found, using {intervals[0].name}")
    events_files = [p for p in csvs if p not in intervals]
    if not events_files:
        raise SystemExit(f"No events CSVs found in {data_dir}")
    return intervals[0], events_files


def run_one(events_path, intervals_path, name, species, args):
    """Run the analysis for one events file. Returns (sheet, figs, power) held in memory:
    sheet = (filename, dataframe), figs = [(filename, figure), ...],
    power = (csv_filename, dataframe, png_filename, figure) or None if it failed."""
    events, _, summary = build_summary(
        str(events_path), str(intervals_path), args.post_light_window, args.sd_filter
    )
    reference, treatments, order = get_condition_order(events)

    print_metric_summary(summary, reference, treatments, order, args.wilcoxon)

    base_colors = ["tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown"]
    palette = {reference: "tab:blue"}
    for cond, color in zip(treatments, base_colors):
        palette[cond] = color

    offsets = {rec: np.random.uniform(-0.1, 0.1) for rec in summary["Recording"].unique()}

    sheet = (
        f"{species}_{name}_sheet.csv",
        summary[SUMMARY_CSV_COLS].sort_values(["Recording", "Condition"]),
    )

    # Figures (one per metric, same as --separate-figs)
    figs = []
    for value_column, title, ylabel in PLOT_PANEL_SPECS:
        suffix = FIG_SUFFIX.get(value_column, value_column.lower())
        fig, ax = plt.subplots(figsize=(4, 4))
        _plot_panel(
            ax, summary, value_column, title, ylabel,
            reference, treatments, order, palette, offsets, args.wilcoxon
        )
        fig.suptitle(f"SD filter: {args.sd_filter}", fontsize=11)
        fig.tight_layout()
        figs.append((f"{species}_{name}_{suffix}.png", fig))

    # Power analysis (same pipeline as power_analysis.py, on this same summary)
    power = None
    try:
        primary_target = args.power_targets[0]
        all_results = {}
        for value_column, label in POWER_METRICS:
            if value_column not in summary.columns:
                continue
            all_results[label] = analyze_metric(
                summary, reference, treatments, value_column,
                args.alpha, args.power_targets, args.max_n
            )

        print_report(all_results, args.alpha, args.power_targets)

        display_df = build_display_table(all_results, primary_target, args.max_n)
        plot_results_table(
            display_df,
            "Power Analysis \u2014 Light-Activation-Normalized SD Metrics",
            args.alpha, primary_target
        )
        power_fig = plt.gcf()  # plot_results_table doesn't return its figure
        power_csv = display_df.drop(columns=["_p_raw", "_n_more_raw"])
        power = (f"{species}_{name}_power.csv", power_csv, f"{species}_{name}_power.png", power_fig)
    except Exception as e:
        print(f"WARNING: power analysis failed for {name}: {e}")

    return sheet, figs, power


def main():
    args = parse_args()

    # ---- Choose data folder ----
    data_path = args.data_path
    if not data_path:
        data_path = ask_directory("Select the folder containing the CSVs")
        if not data_path:
            raise SystemExit("No folder selected.")
    data_dir = Path(data_path).expanduser()
    if not data_dir.is_dir():
        raise SystemExit(f"Not a folder: {data_dir}")

    species = args.species or infer_species(data_dir)
    intervals_path, events_files = find_files(data_dir)

    print(f"Species prefix : {species}")
    print(f"Intervals file : {intervals_path.name}")
    print(f"Events files   : {', '.join(p.name for p in events_files)}")

    # ---- Run every events file (results held in memory) ----
    sheets, figs, powers, failed = [], [], [], []
    for events_path in events_files:
        name = short_name(events_path)
        print("\n" + "#" * 70)
        print(f"# {species}_{name}  ({events_path.name})")
        print("#" * 70)
        try:
            sheet, file_figs, power = run_one(events_path, intervals_path, name, species, args)
            sheets.append(sheet)
            figs.extend(file_figs)
            if power:
                powers.append(power)
        except Exception as e:
            print(f"ERROR processing {events_path.name}: {e}")
            failed.append((events_path.name, str(e)))

    # ---- Save prompt (unless --save_path was given) ----
    folder_name = f"halo_{species}_output{datetime.now().strftime('%y%m%d-%H%M')}"
    if args.save_path:
        out_dir = Path(args.save_path).expanduser() / folder_name
    else:
        chosen = ask_save_folder(folder_name)
        out_dir = Path(chosen).expanduser() if chosen else None

    print("\n" + "=" * 70)
    print(f"Done. Processed {len(events_files) - len(failed)}/{len(events_files)} files.")

    if out_dir:
        figs_dir = out_dir / "figs"
        csvs_dir = out_dir / "csvs"
        power_dir = out_dir / "power"
        figs_dir.mkdir(parents=True, exist_ok=True)
        csvs_dir.mkdir(parents=True, exist_ok=True)
        power_dir.mkdir(parents=True, exist_ok=True)

        for filename, df in sheets:
            df.to_csv(csvs_dir / filename, index=False, float_format="%.8g")
        for filename, fig in figs:
            fig.savefig(figs_dir / filename, dpi=300)
        for csv_name, df, png_name, fig in powers:
            df.to_csv(power_dir / csv_name, index=False)
            fig.savefig(power_dir / png_name, dpi=300, bbox_inches="tight")

        print(f"Output: {out_dir}")
    else:
        print("Nothing saved.")

    for _, fig in figs:
        plt.close(fig)
    for _, _, _, fig in powers:
        plt.close(fig)

    if failed:
        print("Failed:")
        for fname, err in failed:
            print(f"  {fname}: {err}")


if __name__ == "__main__":
    main()