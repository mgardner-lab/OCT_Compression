"""Draw manuscript figures from paired-analysis exports and verified sample panels."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "oct_compression_mpl"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from PIL import Image


PACKAGE = Path(__file__).resolve().parents[2]
INPUTS = PACKAGE / "data" / "figure_inputs"
MODELS = ("resnet18", "resnet50", "mobilenetv2")
MODEL_LABELS = ("ResNet-18", "ResNet-50", "MobileNetV2")
COLORS = ("#0072B2", "#D55E00", "#009E73", "#AA5395", "#525252")
MARKERS = ("o", "s", "^", "D", "v")
TASKS = ("drt_me", "fluid_irf", "fully_attached_vitreous_face", "ir_hrf", "partially_attached_vitreous_face")
TASK_LABELS = ("DRT/ME", "IRF", "FAVF", "IRHRF", "PAVF")
KEY = ["Dataset", "Task", "Model", "Level"]
PLOT_FIELDS = {
    "Accuracy": ("AccuracyPct", "AccuracyLowerPct", "AccuracyUpperPct"),
    "AccuracyChange": ("AccuracyChangePP", "AccuracyChangeLowerPP", "AccuracyChangeUpperPP"),
    "SwitchRate": ("SwitchRatePct", "SwitchLowerPct", "SwitchUpperPct"),
    "GroupAnySwitch": ("GroupAnySwitchPct", "GroupLowerPct", "GroupUpperPct"),
    "BPP": ("MeanBPP", "BPPLower", "BPPUpper"),
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_inputs():
    manifest = pd.read_csv(INPUTS / "SHA256SUMS.csv")
    for row in manifest.itertuples():
        path = INPUTS / row.File
        if path.stat().st_size != row.Bytes or sha256(path) != row.SHA256:
            raise ValueError(f"Figure input changed: {row.File}")
    return len(manifest)


def configure_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 10.5,
        "axes.titlesize": 11, "legend.fontsize": 10.5, "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5, "axes.linewidth": .65, "pdf.fonttype": 42,
        "ps.fonttype": 42, "svg.fonttype": "none", "axes.spines.top": False,
        "axes.spines.right": False, "savefig.facecolor": "white",
    })


def save(fig, out, stem, dpi):
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(out / f"{stem}.{suffix}", dpi=dpi, facecolor="white")
    plt.close(fig)


def summary_to_plot(summary):
    keep = summary.Seed.isna() & summary.Analysis.eq("image_weighted")
    if "Truth" in summary:
        keep &= summary.Truth.eq("ALL")
    s = summary.loc[keep].copy()
    columns = KEY + ["Codec", "Setting", "Name", "NImages", "NPatients", "NGroups", "NSeeds", "ValidBootstrap", "BootstrapTotal"]
    base = s.loc[s.Metric.eq("Accuracy"), columns].copy()
    if base.duplicated(KEY).any():
        raise ValueError("Duplicate seed-mean summary keys")
    for metric, names in PLOT_FIELDS.items():
        z = s.loc[s.Metric.eq(metric), KEY + ["Estimate", "Lower", "Upper"]].copy()
        if z.duplicated(KEY).any():
            raise ValueError(f"Duplicate summary rows for {metric}")
        z[["Estimate", "Lower", "Upper"]] *= 1 if metric == "BPP" else 100
        z = z.rename(columns=dict(zip(["Estimate", "Lower", "Upper"], names)))
        base = base.merge(z, on=KEY, how="left", validate="one_to_one")
    return base


def compare_fields(actual, reference, keys, fields):
    z = actual.merge(reference, on=keys, suffixes=("_new", "_reference"), validate="one_to_one")
    if len(z) != len(reference):
        raise ValueError("A figure reference key is absent from regenerated results")
    maximum = 0.0
    for field in fields:
        a, b = z[field + "_new"].to_numpy(float), z[field + "_reference"].to_numpy(float)
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-8, equal_nan=True, err_msg=field)
        finite = np.isfinite(a) & np.isfinite(b)
        if finite.any():
            maximum = max(maximum, float(np.max(np.abs(a[finite] - b[finite]))))
    return {"rows": len(z), "numeric_values": len(z) * len(fields), "maximum_absolute_difference": maximum}


def figure_data(analysis_dir):
    references = {name: pd.read_csv(INPUTS / file) for name, file in {
        "multiclass": "figure2_3.csv", "olives": "figure4.csv", "q20": "figure6_q20.csv",
        "directions": "figure7_directions.csv", "curves": "figure9_curve_ci.csv",
    }.items()}
    checks = {}
    mode = {"main_figures": "bundled saved summaries", "codec_curves": "bundled saved curve CIs"}
    if analysis_dir is None:
        return references, checks, mode
    analysis_dir = Path(analysis_dir)
    summary = pd.read_csv(analysis_dir / "summary_ci.csv")
    p = summary_to_plot(summary)
    for name, datasets in [("multiclass", ["OCTDL", "Kermany_native4"]), ("olives", ["OLIVES_replication"])]:
        z = p[p.Dataset.isin(datasets)].copy()
        checks[name] = compare_fields(z, references[name], KEY, [x for names in PLOT_FIELDS.values() for x in names])
        references[name] = z
    q = p[p.Codec.eq("jpeg") & p.Setting.eq(20)].copy()
    q = q.rename(columns={a: b for metric in ("SwitchRate", "AccuracyChange")
        for a, b in zip(PLOT_FIELDS[metric], [metric + "Estimate", metric + "Lower", metric + "Upper"])})
    qfields = [m + f for m in ("SwitchRate", "AccuracyChange") for f in ("Estimate", "Lower", "Upper")]
    checks["q20"] = compare_fields(q, references["q20"], KEY[:3], qfields)
    references["q20"] = q
    directions = pd.read_csv(analysis_dir / "direction_cluster_ci.csv")
    z = directions[directions.Seed.isna() & directions.Analysis.eq("image_weighted") &
        directions.Dataset.eq("Kermany_native4") & directions.Model.eq("resnet50") &
        directions.Codec.eq("jpeg") & directions.Setting.eq(20) & directions.Truth.eq("ALL") &
        directions.Metric.eq("RowConditionalRate") & directions.From.ne(directions.To)].copy()
    z["PercentEstimate"] = 100 * z.Estimate
    checks["directions"] = compare_fields(z, references["directions"], ["From", "To"], ["PercentEstimate"])
    references["directions"] = z
    mode["main_figures"] = "regenerated paired-analysis exports"
    ci = analysis_dir / "observed_model_mean_ci.csv"
    if ci.is_file():
        z = pd.read_csv(ci)
        checks["curves"] = compare_fields(z, references["curves"], ["Dataset", "Task", "Codec", "Setting", "Metric"],
            ["MeanBPP", "MeanPct", "LowerCIPct", "UpperCIPct"])
        references["curves"] = z
        mode["codec_curves"] = "regenerated architecture-mean bootstrap curves"
    return references, checks, mode


def codec_axis(ax, codec):
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis="y", color="#dbe2e7", linewidth=.6)
    ax.set_axisbelow(True)
    ax.tick_params(direction="out", length=3)
    if codec == "jpeg":
        ax.set_xlim(100, 0)
        ax.set_xticks([95, 80, 60, 40, 20, 10, 5])
        ax.set_xlabel("JPEG quality (Q)")
    else:
        ax.set_xscale("log")
        ax.set_xlim(1.8, 90)
        ax.set_xticks([2, 5, 10, 20, 40, 80], ["2", "5", "10", "20", "40", "80"])
        ax.minorticks_off()
        ax.set_xlabel("JPEG2000 nominal ratio (CR; log scale)")


def bounds(ax, x, y, lower, upper, color):
    ax.errorbar(x, y, yerr=np.array([y - lower, upper - y]), fmt="none", color=color,
        alpha=.48, linewidth=.6, capsize=1.8, zorder=1)


def main_grids(data, out, dpi):
    for number in (2, 3):
        fig, axes = plt.subplots(2, 2, figsize=(7.36, 6.53))
        fig.subplots_adjust(left=.10, right=.98, bottom=.12, top=.83, hspace=.58, wspace=.27)
        plotted = []
        for row, (dataset, label) in enumerate([("OCTDL", "OCTDL"), ("Kermany_native4", "Kermany")]):
            for col, (codec, clabel) in enumerate([("jpeg", "JPEG"), ("jp2", "JPEG2000")]):
                ax = axes[row, col]
                codec_axis(ax, codec)
                ax.set_title(f"({chr(97+row*2+col)}) {label} - {clabel}", loc="left", fontweight="bold", pad=9)
                curves = []
                for m, model in enumerate(MODELS):
                    z = data[data.Dataset.eq(dataset) & data.Codec.eq(codec) & data.Model.eq(model)].sort_values("Setting")
                    if len(z) != (7 if codec == "jpeg" else 6):
                        raise ValueError(f"Incomplete curve: {dataset}, {model}, {codec}")
                    for metric in (["Accuracy", "SwitchRate"] if number == 2 else ["GroupAnySwitch"]):
                        names = PLOT_FIELDS[metric]
                        x, y, lo, hi = [z[k].to_numpy(float) for k in ["Setting", *names]]
                        if (lo > y + 1e-8).any() or (hi < y - 1e-8).any():
                            raise ValueError("Invalid interval bounds")
                        bounds(ax, x, y, lo, hi, COLORS[m])
                        curves.append((x, y, m, metric))
                        plotted.append({"Dataset": dataset, "Model": model, "Codec": codec, "Metric": metric,
                            "Points": len(z), "Mean": y.tolist(), "Lower": lo.tolist(), "Upper": hi.tolist()})
                for x, y, m, metric in curves:
                    switched = number == 2 and metric == "SwitchRate"
                    ax.plot(x, y, color=COLORS[m], marker=MARKERS[m], linestyle="--" if switched else "-",
                        markerfacecolor="white" if switched else COLORS[m], markersize=4.5, linewidth=1.45, zorder=3)
        handles = [Line2D([], [], color=COLORS[m], marker=MARKERS[m], label=MODEL_LABELS[m], linewidth=1.7) for m in range(3)]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.55, .985), ncol=3, frameon=False)
        if number == 2:
            endpoints = [Line2D([], [], color="#333333", marker="o", label="Accuracy"),
                Line2D([], [], color="#333333", marker="o", markerfacecolor="white", linestyle="--", label="Scans switched")]
            fig.legend(handles=endpoints, loc="upper center", bbox_to_anchor=(.56, .94), ncol=2, frameon=False, fontsize=10)
        fig.text(.017, .48, "Accuracy or scans switched (%)" if number == 2 else "Linked groups with ≥1 switched scan (%)",
            rotation=90, ha="center", va="center", fontsize=10.5)
        fig.text(.55, .025, "Increasing compression strength →", ha="center", fontsize=10)
        stem = "figure2_accuracy_scan_switching" if number == 2 else "figure3_linked_group_switching"
        save(fig, out, stem, dpi)
        (out / f"{stem}_data.json").write_text(json.dumps(plotted, indent=2))


def olives_grid(data, out, dpi):
    fig, axes = plt.subplots(2, 2, figsize=(7.36, 6.53))
    fig.subplots_adjust(left=.10, right=.98, bottom=.12, top=.83, hspace=.58, wspace=.27)
    for row, model in enumerate(MODELS[:2]):
        for col, codec in enumerate(["jpeg", "jp2"]):
            ax = axes[row, col]
            codec_axis(ax, codec)
            ax.set_title(f"({chr(97+row*2+col)}) {MODEL_LABELS[row]} - {'JPEG' if col == 0 else 'JPEG2000'}", loc="left", fontweight="bold", pad=9)
            curves = []
            for b, task in enumerate(TASKS):
                z = data[data.Model.eq(model) & data.Codec.eq(codec) & data.Task.eq(task)].sort_values("Setting")
                if len(z) != (7 if codec == "jpeg" else 6):
                    raise ValueError(f"Incomplete OLIVES curve: {model}, {codec}, {task}")
                x, y, lo, hi = [z[k].to_numpy(float) for k in ["Setting", *PLOT_FIELDS["GroupAnySwitch"]]]
                bounds(ax, x, y, lo, hi, COLORS[b]); curves.append((x, y, b))
            for x, y, b in curves:
                ax.plot(x, y, color=COLORS[b], marker=MARKERS[b], markerfacecolor="white" if b in [1, 3] else COLORS[b],
                    markersize=5.4, linewidth=1.45, clip_on=False, zorder=3)
    handles = [Line2D([], [], color=COLORS[b], marker=MARKERS[b], markerfacecolor="white" if b in [1, 3] else COLORS[b],
        markersize=5.5, linewidth=1.6, label=TASK_LABELS[b]) for b in range(5)]
    fig.text(.55, .982, "Biomarker", ha="center", fontweight="bold")
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.55, .96), ncol=5, frameon=False, columnspacing=.8, handletextpad=.35)
    fig.text(.017, .48, "Linked groups with ≥1 switched scan (%)", rotation=90, ha="center", va="center", fontsize=10.5)
    fig.text(.55, .025, "Increasing compression strength →", ha="center", fontsize=10)
    save(fig, out, "figure4_olives_biomarkers", dpi)


def q20_forest(data, out, dpi):
    groups = [("OCTDL", "seven_class"), ("Kermany_native4", "native_four_class")] + [("OLIVES_replication", t) for t in TASKS]
    labels = ["OCTDL (7 classes)", "Kermany (4 classes)"] + ["OLIVES: " + x for x in TASK_LABELS]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 4.35), sharey=True)
    fig.subplots_adjust(left=.25, right=.98, top=.83, bottom=.22, wspace=.24)
    for panel, metric in enumerate(["SwitchRate", "AccuracyChange"]):
        ax = axes[panel]
        ax.set_ylim(.5, 7.5); ax.set_xlim((0, 16) if panel == 0 else (-6, 2))
        ax.grid(axis="x", color="#e0e5e9", linewidth=.6); ax.set_axisbelow(True)
        for g, (dataset, task) in enumerate(groups):
            if g % 2 == 1:
                ax.axhspan(6.5-g, 7.5-g, color="#f3f6f9", zorder=0)
            z = data[data.Dataset.eq(dataset) & data.Task.eq(task)]
            n = 3 if g < 2 else 2
            if len(z) != n:
                raise ValueError("Q20 task/architecture coverage changed")
            offsets = [.22, 0, -.22] if n == 3 else [.13, -.13]
            color = COLORS[min(g, 2)]
            for m, model in enumerate(MODELS[:n]):
                a = z[z.Model.eq(model)].iloc[0]
                y = 7 - g + offsets[m]
                ax.errorbar(float(a[metric+"Estimate"]), y,
                    xerr=[[float(a[metric+"Estimate"]-a[metric+"Lower"])], [float(a[metric+"Upper"]-a[metric+"Estimate"])]],
                    fmt=MARKERS[m], color=color, markersize=4.5, linewidth=.9, capsize=2)
        ax.set_yticks(range(1, 8), list(reversed(labels)))
        ax.set_title("(a) Prediction switching" if panel == 0 else "(b) Net accuracy change", fontsize=10.5, loc="left", fontweight="bold")
        ax.set_xlabel("Switched predictions (%)" if panel == 0 else "Accuracy change (pp)", fontsize=10)
        ax.tick_params(axis="y", length=0)
        if panel:
            ax.axvline(0, color="#555555", linestyle="--", linewidth=.8)
            ax.spines["left"].set_visible(False)
    fig.suptitle("JPEG quality 20", x=.61, y=.97, fontsize=12, fontweight="bold")
    handles = [Line2D([], [], color="#444444", marker=MARKERS[m], linestyle="none", label=MODEL_LABELS[m]) for m in range(3)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.62, .035), ncol=3, frameon=False, fontsize=9.5)
    save(fig, out, "figure6_q20", dpi)


def directions_plot(data, out, dpi):
    classes = ["CNV", "DME", "DRUSEN", "NORMAL"]
    matrix = np.full((4, 4), np.nan)
    for row in data.itertuples():
        matrix[classes.index(row.From), classes.index(row.To)] = row.PercentEstimate
    if np.isfinite(matrix).sum() != 12:
        raise ValueError("Expected 12 off-diagonal Kermany transitions")
    fig, ax = plt.subplots(figsize=(4.2, 3.5))
    fig.subplots_adjust(left=.22, right=.87, bottom=.20, top=.97)
    cmap = plt.get_cmap("Blues").copy(); cmap.set_bad("#EEEEEE")
    im = ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, vmin=0, vmax=8.5)
    for i in range(4):
        for j in range(4):
            x = matrix[i, j]
            ax.text(j, i, "—" if np.isnan(x) else f"{x:.2f}", ha="center", va="center",
                color="white" if x > 5 else "black", fontsize=10)
    ax.set_xticks(range(4), classes); ax.set_yticks(range(4), classes)
    ax.tick_params(length=0)
    ax.set_xlabel("Compressed prediction"); ax.set_ylabel("Reference prediction")
    bar = fig.colorbar(im, ax=ax, fraction=.055, pad=.05)
    bar.set_label("Row-conditional switches (%)", fontsize=9.5)
    save(fig, out, "figure7_directional_transitions", dpi)
    pd.DataFrame(matrix, index=classes, columns=classes).to_csv(out / "figure7_matrix.csv", index_label="ReferencePrediction")


def codec_curves(data, out, dpi):
    pages = []
    for dataset, task in data[["Dataset", "Task"]].drop_duplicates().itertuples(index=False, name=None):
        z = data[data.Dataset.eq(dataset) & data.Task.eq(task)]
        label = {"OCTDL": "OCTDL", "Kermany_native4": "Kermany", "OLIVES_replication": "OLIVES"}[dataset]
        if dataset == "OLIVES_replication":
            label += ": " + TASK_LABELS[TASKS.index(task)]
        fig, axes = plt.subplots(1, 2, figsize=(7.36, 4.45))
        fig.subplots_adjust(left=.11, right=.98, bottom=.24, top=.72, wspace=.32)
        for e, metric in enumerate(["Accuracy", "SwitchRate"]):
            ax = axes[e]
            ax.set_xscale("log"); ax.set_xlim(.08, 6); ax.set_ylim(0, 100)
            ax.set_xticks([.1, .2, .4, .8, 1.6, 3.2], ["0.1", "0.2", "0.4", "0.8", "1.6", "3.2"])
            ax.minorticks_off(); ax.set_yticks(range(0, 101, 20)); ax.grid(axis="y", color="#dbe2e7", linewidth=.6)
            for c, codec in enumerate(["jpeg", "jp2"]):
                q = z[z.Codec.eq(codec) & z.Metric.eq(metric)].sort_values("MeanBPP")
                if len(q) != (7 if codec == "jpeg" else 6):
                    raise ValueError("Incomplete architecture-mean bitrate curve")
                x, y, low, high = [q[k].to_numpy(float) for k in ["MeanBPP", "MeanPct", "LowerCIPct", "UpperCIPct"]]
                ax.fill_between(x, low, high, color=COLORS[c], alpha=.18, linewidth=0)
                ax.plot(x, y, color=COLORS[c], marker=MARKERS[c], markersize=4.8, linewidth=1.7)
            ax.set_xlabel("Achieved bitrate (bits/pixel; log scale)", fontsize=9.5)
            ax.set_ylabel("Accuracy (%)" if e == 0 else "Scans switched (%)")
            ax.set_title("(a) Accuracy" if e == 0 else "(b) Scan switching", loc="left", fontweight="bold")
        n = int(z.NArchitectures.iloc[0])
        fig.suptitle(label, y=.98, fontsize=12, fontweight="bold")
        fig.text(.5, .895, f"{n} architectures; shading = pointwise 95% bootstrap CI", ha="center", fontsize=9.5)
        handles = [Line2D([], [], color=COLORS[c], marker=MARKERS[c], linewidth=1.8, label=x) for c, x in enumerate(["JPEG", "JPEG2000"])]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.53, .865), ncol=2, frameon=False, fontsize=11)
        fig.text(.55, .045, "Lower bitrate indicates stronger compression", ha="center", fontsize=9.5)
        stem = "figure9_kermany_bitrate" if dataset == "Kermany_native4" else f"supp_codec_{dataset.lower()}_{task}"
        save(fig, out, stem, dpi); pages.append(stem)
    return pages


def compression_examples(out, dpi):
    root = INPUTS / "compression_examples"
    manifest = pd.read_csv(root / "panel_manifest.csv")
    fig = plt.figure(figsize=(7.1, 7.7))
    gs = fig.add_gridspec(3, 3, height_ratios=[.46, .70, 1.0], left=.10, right=.99, top=.89, bottom=.04, hspace=.56, wspace=.055)
    for row, label in enumerate(["OCTDL\nLabel: ERM", "Kermany\nLabel: DRUSEN", "OLIVES DRT/ME\nLabel: absent"]):
        for col in range(3):
            r = manifest.iloc[row*3+col]
            array = np.asarray(Image.open(root / r.Filename))
            if array.shape[:2] != (r.HeightPixels, r.WidthPixels):
                raise ValueError("Compression example dimensions changed")
            if sha256(root / r.Filename) != r.PNG_SHA256:
                raise ValueError("Compression example PNG changed")
            ax = fig.add_subplot(gs[row, col])
            ax.imshow(array, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True); spine.set_color("#C15B16" if r.SwitchedFromReference else "#777777")
                spine.set_linewidth(1.3 if r.SwitchedFromReference else .5)
            ax.set_title(f"({r.Panel}) Prediction: {r.Prediction}", color="#A7440A" if r.SwitchedFromReference else "#123F59", fontsize=9, fontweight="bold", pad=4)
            if row == 0:
                ax.text(.5, 1.40, ["Distributed reference", "JPEG Q20", "JPEG Q5"][col], transform=ax.transAxes, ha="center", fontsize=11, fontweight="bold")
            if col == 0:
                ax.text(-.13, .5, label, transform=ax.transAxes, rotation=90, ha="center", va="center", fontsize=9.5, fontweight="bold")
    fig.suptitle("Selected scans: ResNet-50, seed 22", y=.975, fontsize=11)
    save(fig, out, "figure5_compression_examples", dpi)


def gradcam_examples(out, dpi):
    root = INPUTS / "gradcam_examples"
    data = pd.read_csv(root / "panel_manifest.csv")
    fig = plt.figure(figsize=(7.1, 8.9))
    gs = fig.add_gridspec(6, 4, height_ratios=[1, 1, .40, 1, 1, 1], left=.09, right=.99, bottom=.11, top=.90, hspace=.32, wspace=.06)
    first_axes = {}
    for record in data.itertuples():
        row = int(record.FigureRow)-1 + (3 if record.Panel == "B" else 0)
        col = int(record.FigureColumn)-1
        ax = fig.add_subplot(gs[row, col]); path = root / record.Filename
        if sha256(path) != record.PNG_SHA256:
            raise ValueError("Grad-CAM example PNG changed")
        a = np.asarray(Image.open(path)); ax.imshow(a, cmap="gray", vmin=0, vmax=255, interpolation="nearest"); ax.set_axis_off()
        first_axes.setdefault(record.Panel, ax)
        if record.FigureRow == 1:
            condition = "Reference" if record.Condition == "reference" else "JPEG Q20"
            state = "correct" if record.Correct else "incorrect"
            ax.set_title(f"{condition}\nPredicted: {record.Prediction} ({state})", fontsize=8, color="#0F506F" if record.Correct else "#A7440A", pad=5)
        elif col == 0:
            target = "Present" if record.Panel == "A" else str(record.ClassExplained).upper()
            ax.text(-.08, .5, target, rotation=90, transform=ax.transAxes, ha="right", va="center", fontsize=9)
    for panel, title in [("A", "(a) OLIVES DRT/ME | Dataset label: absent"), ("B", "(b) Kermany | Dataset label: CNV")]:
        ax = first_axes[panel]; position = ax.get_position()
        # Header positions use the allocated row, not each image's aspect-
        # constrained axis position; control and switching scans differ in width.
        row_index = 0 if panel == "A" else 3
        row_top = gs[row_index, 0].get_position(fig).y1
        fig.text(.09, row_top + .072, title, fontsize=10, fontweight="bold")
        fig.text(.305, row_top + .048, "Switching scan", ha="center", fontsize=9)
        fig.text(.765, row_top + .048, "Matched stable control", ha="center", fontsize=9)
    bar = fig.add_axes([.33, .060, .36, .012])
    gradient = np.linspace(0, 1, 256)[None, :]
    bar.imshow(gradient, aspect="auto", cmap="turbo", extent=[0, 1, 0, 1])
    bar.set_yticks([]); bar.set_xticks([0, .5, 1]); bar.tick_params(labelsize=8, length=2)
    bar.set_xlabel("Relative positive activation (within each pair)", fontsize=8)
    save(fig, out, "figure8_gradcam_examples", dpi)


def workflow(out, dpi):
    fig, ax = plt.subplots(figsize=(7.1, 6.2)); fig.subplots_adjust(left=.015, right=.985, bottom=.015, top=.985)
    ax.set_xlim(0, 100); ax.set_ylim(-6, 100); ax.set_axis_off()
    def box(x, y, w, h, title, body="", color="#e7f0f7"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.3,rounding_size=1.5", linewidth=.8, edgecolor="#33444e", facecolor=color))
        ax.text(x+w/2, y+h/2+(1.5 if body else 0), title, ha="center", va="center", fontsize=10, fontweight="bold", color="#143b56")
        if body:
            ax.text(x+w/2, y+h/2-2.5, body, ha="center", va="center", fontsize=8.6)
    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, linewidth=1, color="#333333"))
    box(5, 84, 27, 12, "OCTDL", "Seven disease classes")
    box(37, 84, 27, 12, "Kermany", "Four disease classes")
    box(69, 84, 27, 12, "OLIVES", "Five binary biomarkers")
    for x in [18.5, 50.5, 82.5]:
        ax.plot([x, x, 50.5], [84, 80, 80], color="#333333", linewidth=1)
    arrow((50.5, 80), (50.5, 75))
    box(15, 65, 71, 10, "Patient IDs and duplicate-linked groups", "No patient or linked group spans partitions", color="#eef4f1")
    arrow((50.5, 65), (50.5, 60))
    for x in [18.5, 50.5, 82.5]:
        ax.plot([50.5, x], [60, 60], color="#333333", linewidth=1)
        arrow((x, 60), (x, 57))
    box(5, 47, 27, 10, "Training", "Fit network parameters", color="white")
    box(37, 47, 27, 10, "Validation", "Select checkpoint / thresholds", color="white")
    box(69, 47, 27, 10, "Held-out test", "Distributed reference scans", color="white")
    arrow((18.5, 47), (18.5, 41)); arrow((50.5, 47), (39, 41)); arrow((82.5, 47), (82.5, 41))
    box(5, 27, 57, 14, "Transfer learning", "ResNet-18 / ResNet-50 / MobileNetV2*\nThree seeds; 24 fitted networks")
    box(69, 27, 27, 14, "Compression", "JPEG: 7 qualities\nJPEG2000: 6 nominal ratios", color="#f9eadd")
    arrow((33.5, 27), (33.5, 22)); arrow((82.5, 27), (82.5, 22))
    box(5, 12, 91, 10, "Frozen inference: reference and compressed scans", "Identical model, preprocessing and validation-selected decision rules", color="#eef4f1")
    arrow((50.5, 12), (50.5, 9))
    box(5, 1, 91, 8, "Paired outcomes and storage costs", "Accuracy; switching and error direction; linked-group bootstrap intervals", color="white")
    ax.text(5, -3, "*MobileNetV2 used for OCTDL and Kermany; OLIVES uses two architectures.", fontsize=7.2, color="#555555")
    save(fig, out, "figure1_workflow", dpi)


def table2(data, out):
    ordered = []
    group_keys = [("OCTDL", "seven_class", "OCTDL (7)"), ("Kermany_native4", "native_four_class", "Kermany (4)")]
    group_keys += [("OLIVES_replication", task, label) for task, label in zip(TASKS, TASK_LABELS)]
    for dataset, task, label in group_keys:
        for model in MODELS[:2 if dataset == "OLIVES_replication" else 3]:
            z = data[data.Dataset.eq(dataset) & data.Task.eq(task) & data.Model.eq(model)]
            ref = z[z.Codec.eq("reference")].iloc[0]; q20 = z[z.Codec.eq("jpeg") & z.Setting.eq(20)].iloc[0]
            row = {"Dataset": dataset, "Task": task, "CohortTask": label, "Model": model}
            for metric, source in [("ReferenceAccuracy", ref), ("SwitchRate", q20), ("AccuracyChange", q20)]:
                source_names = PLOT_FIELDS["Accuracy" if metric == "ReferenceAccuracy" else metric]
                for field, value in zip(("Estimate", "Lower", "Upper"), source_names):
                    row[metric+field] = float(source[value])
            ordered.append(row)
    result = pd.DataFrame(ordered)
    result.to_csv(out / "table2_q20.csv", index=False)
    lines = [r"\begin{table}[t]", r"\centering", r"\caption{Reference accuracy and paired JPEG quality-20 outcomes. Entries are means across three fixed training seeds [pointwise 95\% linked-group bootstrap confidence intervals].}",
        r"\label{tab:jpeg20}", r"\begingroup\fontsize{9}{10.5}\selectfont", r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrr@{}}", r"\toprule",
        r"Cohort/task & Model & \shortstack{Reference\\accuracy (\%)} & \shortstack{Q20\\switched (\%)} & \shortstack{Accuracy\\change (pp)} \\", r"\midrule"]
    short = dict(zip(MODELS, ["R18", "R50", "MV2"]))
    for row in result.to_dict("records"):
        values = []
        for metric in ["ReferenceAccuracy", "SwitchRate", "AccuracyChange"]:
            a, lo, hi = [row[metric+k] for k in ["Estimate", "Lower", "Upper"]]
            estimate = f"{a:+.2f}" if metric == "AccuracyChange" and abs(a) >= .005 else f"{a:.2f}"
            values.append(f"${estimate}\\,[{lo:.2f},{hi:.2f}]$")
        lines.append(row["CohortTask"] + " & " + short[row["Model"]] + " & " + " & ".join(values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular*}", r"\endgroup", r"\par\smallskip",
        r"\begin{minipage}{\linewidth}\fontsize{8}{9.5}\selectfont\raggedright",
        r"\textit{Note.} R18, ResNet-18; R50, ResNet-50; MV2, MobileNetV2. Accuracy change is compressed minus reference, in percentage points. All OLIVES outputs share 13 held-out patients. Q20 is illustrative; intervals including zero do not establish equivalence.",
        r"\end{minipage}", r"\end{table}"]
    (out / "table2_q20.tex").write_text("\n".join(lines)+"\n")
    return result


def reproduce_figures(output_dir, analysis_dir=None, dpi=300):
    out = Path(output_dir).resolve(); out.mkdir(parents=True, exist_ok=True)
    configure_style(); n_inputs = verify_inputs()
    data, checks, modes = figure_data(analysis_dir)
    for key in ["multiclass", "olives", "q20", "directions", "curves"]:
        data[key].to_csv(out / f"input_{key}.csv", index=False)
    workflow(out, dpi)
    main_grids(data["multiclass"], out, dpi)
    olives_grid(data["olives"], out, dpi)
    q20_forest(data["q20"], out, dpi)
    directions_plot(data["directions"], out, dpi)
    curve_pages = codec_curves(data["curves"], out, dpi)
    compression_examples(out, dpi)
    gradcam_examples(out, dpi)
    result = table2(pd.concat([data["multiclass"], data["olives"]], ignore_index=True), out)
    receipt = {"state": "passed", "figure_inputs_verified": n_inputs, "figure_numbers": list(range(1, 10)),
        "codec_pages": curve_pages, "table2_rows": len(result), "numeric_reference_checks": checks, "input_modes": modes,
        "sample_images": 9, "gradcam_sample_panels": 20, "dpi": dpi, "matplotlib": matplotlib.__version__,
        "numpy": np.__version__, "pandas": pd.__version__, "new_training": False, "new_inference": False,
        "new_encoding": False, "new_gradcam": False, "figure_scope": "Data-equivalent Python layouts; original MATLAB-rendered targets included separately. Font/layout variation is expected.",
        "files": [{"File": p.name, "Bytes": p.stat().st_size, "SHA256": sha256(p)} for p in sorted(out.iterdir()) if p.is_file()]}
    (out / "figure_reproduction.json").write_text(json.dumps(receipt, indent=2)+"\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PACKAGE / "results" / "figures")
    parser.add_argument("--analysis-dir", type=Path, help="Directory containing regenerated summary_ci.csv and direction_cluster_ci.csv")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    receipt = reproduce_figures(args.out, args.analysis_dir, args.dpi)
    print(f"Figures 1-9 and Table 2 written to {args.out}; {receipt['figure_inputs_verified']} inputs verified.")


if __name__ == "__main__":
    main()
