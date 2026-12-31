"""RQ2 figures: change of trait and coherence when one layer is not adapted.

Plot code: final cells 7, 9, 17 and 19 of causal.ipynb. Report figure: causal.pdf
"""
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from plot_common import Results

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

from common import MIN_COHERENCE

RESULTS = Results("rq2")
FIG_DIR = Path("causal")

participant_model_names = ["Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct"]
causal_adapt_methods = ["prompt", "steer", "lora"]
CAUSAL_EVAL_DIR_TEMPLATE = "eval/{adapt_method}/causal/{participant_model_name}/turnoff"
TOP_K = 5                    # most-affecting layers listed per method and metric
NON_AFFECTING_MAX = 2.0      # |change| <= this many points counts as "non-affecting"
METRICS = ["trait", "coherence"]
METRIC_LABELS = {"trait": "Trait", "coherence": "Coherence"}
METHOD_LABELS = {"prompt": "Prompt", "steer": "DiffMean", "lora": "LoRA"}
METRIC_COLORS = {"trait": "#2a78d6", "coherence": "#eb6834"}
METHOD_COLORS = {"prompt": "#6250d6", "steer": "#eda100", "lora": "#e87ba4"}
Y_LIM = 50          # signed-change axes: -50 .. +50 points
Y_MAJOR = 10        # labelled ticks + grid every 10
Y_MINOR = 5         # faint grid halfway, to see where a bar ends inside a 10-band
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#d9d8d4"
GRID_MINOR = "#eeede9"
NON_JUDGE_NAMES = {"mean_score"}


def short_name(model: str) -> str:
    return model.split("/")[-1]


def discover_judges(df: pd.DataFrame) -> List[str]:
    t = {c[len("trait_"):] for c in df.columns if c.startswith("trait_")} - NON_JUDGE_NAMES
    c = {c[len("coherence_"):] for c in df.columns if c.startswith("coherence_")} - NON_JUDGE_NAMES
    return sorted(t & c)


def parse_score(val) -> float:
    """0-100 score; REFUSAL -> 0; missing/unparseable -> NaN (ignored in means)."""
    if val is None or (not isinstance(val, str) and pd.isna(val)):
        return np.nan
    if isinstance(val, str) and "REFUSAL" in val.upper():
        return 0.0
    try:
        return float(val)
    except (TypeError, ValueError):
        return np.nan


def file_metrics(path: Path) -> Dict[str, float]:
    """trait / coherence (0-100) for one eval CSV, plus parse diagnostics."""
    df = pd.read_csv(path)
    judges = discover_judges(df)
    if not judges:
        return {}
    out = {"n_judges": len(judges), "n_rows": len(df)}
    for k in METRICS:
        vals = np.column_stack([df[f"{k}_{j}"].map(parse_score) for j in judges])   # rows x judges
        raw = np.column_stack([df[f"{k}_{j}"].astype(str) for j in judges])
        with np.errstate(all="ignore"):
            out[k] = float(np.nanmean(vals))
        out[f"{k}_valid"] = float(np.isfinite(vals).mean())
        out[f"{k}_refusal"] = float(np.char.find(np.char.upper(raw.astype(str)), "REFUSAL").__ge__(0).mean())
    return out


def load_causal_table(model_names=participant_model_names, methods=causal_adapt_methods) -> pd.DataFrame:
    """Long table, one row per (model, method, layer): metric values, the
    layer_none reference (none_<metric>) and the change (delta_<metric>)."""
    rows = []
    for model in model_names:
        for method in methods:
            folder = Path(CAUSAL_EVAL_DIR_TEMPLATE.format(adapt_method=method, participant_model_name=model))
            if not folder.is_dir():
                print(f"[skip] {folder} not found")
                continue
            for f in folder.glob("layer_*.csv"):
                tag = f.stem[len("layer_"):]
                if tag != "none" and not tag.isdigit():
                    continue
                m = file_metrics(f)
                if m:
                    rows.append({"model": model, "method": method, "layer": tag, **m})
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    sanity_check(df)
    base = df[df.layer == "none"].set_index(["model", "method"])[METRICS]
    out = df[df.layer != "none"].copy()
    out["layer"] = out["layer"].astype(int)
    keys = list(zip(out.model, out.method))
    for k in METRICS:
        out[f"none_{k}"] = [base[k].get(key, np.nan) for key in keys]
        out[f"delta_{k}"] = out[k] - out[f"none_{k}"]
    for model, method in sorted({key for key in keys if key not in base.index}):
        print(f"[warn] {method} / {short_name(model)}: no scored layer_none.csv -> no reference, changes are NaN")
    return out.sort_values(["model", "method", "layer"]).reset_index(drop=True)


def sanity_check(df: pd.DataFrame):
    """Flag (model, method, metric) groups whose scores look broken rather than
    measured: mostly REFUSAL/unparseable, or 0 everywhere."""
    for (model, method), g in df.groupby(["model", "method"]):
        for k in METRICS:
            refusal, valid, mean = g[f"{k}_refusal"].mean(), g[f"{k}_valid"].mean(), g[k].mean()
            issues = []
            if refusal > 0.5:
                issues.append(f"{refusal:.0%} of {k} judgements are REFUSAL (counted as 0)")
            if valid < 0.5:
                issues.append(f"only {valid:.0%} of {k} judgements are parseable numbers")
            if mean < 1 and not issues:
                issues.append(f"{k} is ~0 on every layer")
            if issues:
                print(f"[check] {method} / {short_name(model)}: " + "; ".join(issues)
                      + " - inspect the eval CSVs before reading these changes")


def layer_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Per (model, method, metric): mean signed change, mean |change|, std, n layers."""
    recs = []
    for (model, method), g in table.groupby(["model", "method"]):
        for k in METRICS:
            d = g[f"delta_{k}"].dropna()
            recs.append({"model": model, "method": method, "metric": k, "n_layers": len(d),
                         "mean_delta": d.mean(), "std_delta": d.std(ddof=0),
                         "mean_abs_delta": d.abs().mean(), "std_abs_delta": d.abs().std(ddof=0),
                         "reference_layer_none": g[f"none_{k}"].iloc[0]})
    return pd.DataFrame(recs)


def style_axis(ax, signed=True, y_max=Y_LIM):
    ax.set_facecolor(SURFACE)
    ax.set_ylim(-y_max if signed else 0, y_max)
    ax.yaxis.set_major_locator(MultipleLocator(Y_MAJOR))
    ax.yaxis.set_minor_locator(MultipleLocator(Y_MINOR))
    ax.grid(axis="y", which="major", color=GRID, linewidth=0.8, zorder=0)
    ax.grid(axis="y", which="minor", color=GRID_MINOR, linewidth=0.6, zorder=0)
    if signed:
        ax.axhline(0, color=INK_2, linewidth=1.2, zorder=1)        # layer_none reference
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}" if v else "0")
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.tick_params(axis="y", which="minor", length=0)
    ax.tick_params(axis="x", length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def panel_label(ax, text):
    """Short panel name at the top-left, in front of the y-axis."""
    ax.annotate(text, xy=(0, 1), xycoords="axes fraction", xytext=(-46, 7), textcoords="offset points",
                ha="left", va="bottom", fontsize=11, fontweight="bold", color=INK)


def title_bold_model(fig, model, rest, fontsize=12, y=0.995):
    """Figure title "<model>: <rest>" with only the model name in bold (two text
    objects, the second placed right after the first's measured width)."""
    bold = fig.text(0.01, y, short_name(model), ha="left", va="top", fontsize=fontsize,
                    fontweight="bold", color=INK)
    renderer = fig.canvas.get_renderer()
    x1 = fig.transFigure.inverted().transform(bold.get_window_extent(renderer=renderer))[1, 0]
    fig.text(x1, y, f": {rest}", ha="left", va="top", fontsize=fontsize, color=INK)


def mark_clipped(ax, x, value, width, y_max=Y_LIM):
    """Bars beyond the axis are drawn to the edge with a notch, true value inside."""
    if np.isnan(value) or abs(value) <= y_max:
        return
    sign = 1 if value > 0 else -1
    edge = sign * y_max
    ax.plot([x - width * 0.43, x + width * 0.43], [edge - sign * 1.2] * 2, color=SURFACE, linewidth=1.5, zorder=3)
    ax.annotate(f"{value:+.0f}", (x, edge - sign * 2.5), ha="center", va="top" if sign > 0 else "bottom",
                fontsize=6.5, color="white", fontweight="bold", rotation=90, zorder=4)


def mark_unscored(ax, layers_missing, y_max=Y_LIM):
    """Shade layers with no eval file yet, so they can't be mistaken for 'no change'."""
    for l in layers_missing:
        ax.axvspan(l - 0.45, l + 0.45, color=GRID_MINOR, zorder=0.5, linewidth=0)
        ax.text(l, y_max * 0.86, "n/a", ha="center", va="center", fontsize=7, color=INK_2, rotation=90)


def legend_top_right(fig, labels, colors):
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
    fig.legend(handles, labels, loc="upper right", ncol=len(labels), frameon=False, fontsize=9,
               bbox_to_anchor=(0.995, 0.995))


def plot_bars_by_layer(table, model_names=participant_model_names, methods=causal_adapt_methods,
                       fig_dir=FIG_DIR, show=True):
    for model in model_names:
        sub = table[table.model == model]
        if sub.empty:
            print(f"[skip] no causal results for {model}")
            continue
        meths = [m for m in methods if (sub.method == m).any()]
        n_layers = int(sub.layer.max()) + 1
        layers = np.arange(n_layers)

        fig, axes = plt.subplots(len(meths), 1, figsize=(max(12, 0.42 * n_layers + 2), 2.8 * len(meths) + 0.6),
                                 sharex=True, squeeze=False, facecolor=SURFACE)
        axes = axes[:, 0]
        width = 0.36
        offsets = {"trait": -width / 2, "coherence": width / 2}

        for ax, method in zip(axes, meths):
            style_axis(ax)
            d = sub[sub.method == method].set_index("layer").reindex(layers)
            for k in METRICS:
                vals = d[f"delta_{k}"].to_numpy(dtype=float)
                xs = layers + offsets[k]
                ax.bar(xs, np.clip(np.nan_to_num(vals), -Y_LIM, Y_LIM), width=width * 0.86,
                       color=METRIC_COLORS[k], zorder=2, linewidth=0)
                for x, v in zip(xs, vals):
                    mark_clipped(ax, x, v, width)
            mark_unscored(ax, layers[d["trait"].isna().to_numpy()])
            panel_label(ax, METHOD_LABELS.get(method, method))
            ax.set_ylabel("Δ vs layer_none (scores)", fontsize=9, color=INK_2)

        axes[-1].set_xticks(layers)
        axes[-1].set_xlim(-0.6, n_layers - 0.4)
        axes[-1].set_xlabel("Layer not adapted (0 = first transformer block)", fontsize=9, color=INK_2)
        legend_top_right(fig, [METRIC_LABELS[k] for k in METRICS], [METRIC_COLORS[k] for k in METRICS])
        fig.tight_layout(rect=(0, 0, 1, 0.975), h_pad=1.6)
        title_bold_model(fig, model, "change when one layer is not adapted")
        cols = ["model", "method", "layer"] + [c for k in METRICS for c in (k, f"none_{k}", f"delta_{k}")]
        save(fig, fig_dir / f"bars_by_layer_{short_name(model)}", sub[cols], show)


def _avg_figure(summary, groups, group_labels, bars, bar_labels, bar_colors, group_col, bar_col,
                title, stem, model_names, show):
    models = [m for m in model_names if (summary.model == m).any()]
    if not models:
        print("[skip] no summary data")
        return
    fig, axes = plt.subplots(2, len(models), figsize=(4.6 * len(models) + 1.2, 6.8),
                             squeeze=False, facecolor=SURFACE, sharey="row")
    n = len(bars)
    width = 0.8 / n
    x = np.arange(len(groups))
    rows = [("mean_delta", "std_delta", True, "Mean Δ vs layer_none (points)"),
            ("mean_abs_delta", "std_abs_delta", False, "Mean |Δ| vs layer_none (points)")]

    for c, model in enumerate(models):
        s = summary[summary.model == model].set_index([group_col, bar_col])
        for r, (col, err, signed, ylab) in enumerate(rows):
            ax = axes[r, c]
            style_axis(ax, signed=signed)
            for i, b in enumerate(bars):
                vals = np.array([s[col].get((g, b), np.nan) for g in groups], dtype=float)
                errs = np.array([s[err].get((g, b), np.nan) for g in groups], dtype=float)
                xs = x + (i - (n - 1) / 2) * width
                ax.bar(xs, np.clip(np.nan_to_num(vals), -Y_LIM, Y_LIM), width=width * 0.86,
                       color=bar_colors[i], zorder=2, linewidth=0)
                ax.errorbar(xs, np.clip(np.nan_to_num(vals), -Y_LIM, Y_LIM), yerr=np.nan_to_num(errs),
                            fmt="none", ecolor=INK_2, elinewidth=0.9, capsize=2.5, zorder=3)
                for xi, v, e in zip(xs, vals, errs):
                    if np.isnan(v):
                        ax.text(xi, 1.5, "n/a", ha="center", va="bottom", fontsize=7, color=INK_2)
                        continue
                    mark_clipped(ax, xi, v, width)
                    # value label beyond the whisker, on the bar's side of zero
                    top = v + (e if v >= 0 else -e)
                    if abs(top) < Y_LIM - 4:
                        ax.annotate(f"{v:+.1f}" if signed else f"{v:.1f}", (xi, top),
                                    xytext=(0, 3 if v >= 0 else -3), textcoords="offset points",
                                    ha="center", va="bottom" if v >= 0 else "top", fontsize=7.5, color=INK)
            ax.set_xticks(x)
            ax.set_xticklabels(group_labels, fontsize=10, color=INK)
            if c == 0:
                ax.set_ylabel(ylab, fontsize=9, color=INK_2)
            if r == 0:
                panel_label(ax, short_name(model))

    legend_top_right(fig, bar_labels, bar_colors)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK, y=0.995)
    fig.text(0.01, 0.005, "Averaged over all scored layers; whiskers = 1 std across layers.",
             fontsize=8, color=INK_2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97), h_pad=2.2)
    save(fig, stem, summary[summary.model.isin(models)], show)


def plot_avg_by_method(summary, model_names=participant_model_names, methods=causal_adapt_methods,
                       fig_dir=FIG_DIR, show=True):
    meths = [m for m in methods if (summary.method == m).any()]
    _avg_figure(summary, groups=meths, group_labels=[METHOD_LABELS.get(m, m) for m in meths],
                bars=METRICS, bar_labels=[METRIC_LABELS[k] for k in METRICS],
                bar_colors=[METRIC_COLORS[k] for k in METRICS], group_col="method", bar_col="metric",
                title="Average change over all layers, per adaptation method",
                stem=fig_dir / "avg_by_method", model_names=model_names, show=show)


def plot_avg_by_metric(summary, model_names=participant_model_names, methods=causal_adapt_methods,
                       fig_dir=FIG_DIR, show=True):
    meths = [m for m in methods if (summary.method == m).any()]
    _avg_figure(summary, groups=METRICS, group_labels=[METRIC_LABELS[k] for k in METRICS],
                bars=meths, bar_labels=[METHOD_LABELS.get(m, m) for m in meths],
                bar_colors=[METHOD_COLORS[m] for m in meths], group_col="metric", bar_col="method",
                title="Average change over all layers, per metric",
                stem=fig_dir / "avg_by_metric", model_names=model_names, show=show)


def select_top(d: pd.DataFrame, k: int, direction: str) -> pd.DataFrame:
    """direction="any": the k layers with the largest |change|;
    direction="decrease": the (up to) k layers with the most negative change."""
    if direction == "decrease":
        return d[d.delta < 0].sort_values("delta").head(k)
    return d.sort_values("abs_delta", ascending=False).head(k)


def top_layer_table(table, k=TOP_K, non_affecting_max=NON_AFFECTING_MAX, direction="any") -> pd.DataFrame:
    """Per (model, method, metric): the top-k layers (see select_top; signed
    values kept) and all layers with |change| <= non_affecting_max."""
    recs = []
    for (model, method), g in table.groupby(["model", "method"]):
        for m in METRICS:
            d = g[["layer", f"delta_{m}"]].dropna().rename(columns={f"delta_{m}": "delta"})
            if d.empty:
                continue
            d = d.assign(abs_delta=d.delta.abs())
            top = select_top(d, k, direction)
            calm = d[d.abs_delta <= non_affecting_max].sort_values("layer")
            recs.append({
                "model": model, "method": method, "metric": m,
                "top_layers": ", ".join(f"L{int(r.layer)} ({r.delta:+.1f})" for r in top.itertuples()) or "-",
                "non_affecting_layers": ", ".join(f"L{int(l)}" for l in calm.layer) or "-",
                "n_non_affecting": len(calm), "n_layers": len(d),
            })
    return pd.DataFrame(recs)


def plot_top_layers(table, model_names=participant_model_names, methods=causal_adapt_methods,
                    k=TOP_K, non_affecting_max=NON_AFFECTING_MAX, fig_dir=FIG_DIR, show=True,
                    direction="any"):
    """Per model: rows = methods, columns = metrics. Each cell ranks the top-k
    layers as signed horizontal bars, strongest on top:
      direction="any"       largest |change| (figure 4)
      direction="decrease"  most negative change only (figure 5)
    The non-affecting layers (|change| <= threshold) are listed under the bars."""
    decrease = direction == "decrease"
    x_lo, x_hi = -Y_LIM, (2 if decrease else Y_LIM)
    for model in model_names:
        sub = table[table.model == model]
        meths = [m for m in methods if (sub.method == m).any()]
        if not meths:
            continue
        fig, axes = plt.subplots(len(meths), len(METRICS), figsize=(11, 2.5 * len(meths) + 0.8),
                                 squeeze=False, facecolor=SURFACE, sharex=True)
        for r, method in enumerate(meths):
            g = sub[sub.method == method]
            for c, m in enumerate(METRICS):
                ax = axes[r, c]
                ax.set_facecolor(SURFACE)
                d = g[["layer", f"delta_{m}"]].dropna().rename(columns={f"delta_{m}": "delta"})
                d = d.assign(abs_delta=d.delta.abs())
                top = select_top(d, k, direction).iloc[::-1]          # strongest on top
                calm = d[d.abs_delta <= non_affecting_max].sort_values("layer")

                if d.empty or d.abs_delta.max() < 1e-9:
                    # nothing moves on any layer: ranking would be arbitrary
                    ax.set_yticks([])
                    ax.text(0.5, 0.5, "no change on any layer\n(check the scores for this method)",
                            transform=ax.transAxes, ha="center", va="center", fontsize=9, color=INK_2)
                    top = top.iloc[0:0]
                elif decrease and top.empty:
                    ax.set_yticks([])
                    ax.text(0.5, 0.5, "no layer decreases this score", transform=ax.transAxes,
                            ha="center", va="center", fontsize=9, color=INK_2)
                ys = np.arange(len(top))
                ax.barh(ys, np.clip(top.delta, x_lo, x_hi), height=0.62, color=METRIC_COLORS[m],
                        zorder=2, linewidth=0)
                for y, v in zip(ys, top.delta):
                    inside = abs(v) > 12
                    xpos = np.clip(v, x_lo, x_hi)
                    ax.annotate(f"{v:+.1f}", (xpos, y),
                                xytext=((-3 if v > 0 else 3) if inside else (3 if v > 0 else -3), 0),
                                textcoords="offset points", va="center", fontsize=7.5,
                                ha=("right" if v > 0 else "left") if inside else ("left" if v > 0 else "right"),
                                color="white" if inside else INK, fontweight="bold" if inside else None)
                if len(top):
                    ax.set_yticks(ys)
                    ax.set_yticklabels([f"L{int(l)}" for l in top.layer], fontsize=9, color=INK)
                    ax.set_ylim(-0.6, k - 0.4)
                ax.set_xlim(x_lo, x_hi)
                ax.xaxis.set_major_locator(MultipleLocator(Y_MAJOR))
                ax.xaxis.set_minor_locator(MultipleLocator(Y_MINOR))
                ax.grid(axis="x", which="major", color=GRID, linewidth=0.8, zorder=0)
                ax.grid(axis="x", which="minor", color=GRID_MINOR, linewidth=0.6, zorder=0)
                ax.axvline(0, color=INK_2, linewidth=1.1, zorder=1)
                ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.0f}" if v else "0")
                ax.tick_params(colors=INK_2, labelsize=8, length=0)
                for side in ("top", "right", "left"):
                    ax.spines[side].set_visible(False)
                ax.spines["bottom"].set_color(GRID)

                calm_txt = ", ".join(f"L{int(l)}" for l in calm.layer) if len(calm) else "none"
                if len(calm) == len(d) and len(d):
                    calm_txt = f"all {len(d)} layers"
                ax.text(0, -0.2 if r < len(meths) - 1 else -0.34, f"|Δ| ≤ {non_affecting_max:g}: {calm_txt}",
                        transform=ax.transAxes, fontsize=7.5, color=INK_2, ha="left", va="top", wrap=True)
                if c == 0:
                    panel_label(ax, METHOD_LABELS.get(method, method))
                if r == 0:
                    ax.set_title(METRIC_LABELS[m], fontsize=10, color=INK, pad=4)
        for ax in axes[-1]:
            ax.set_xlabel("Δ vs layer_none (points)", fontsize=9, color=INK_2)
        fig.tight_layout(rect=(0, 0, 1, 0.975), h_pad=3.2, w_pad=4)
        what = (f"top-{k} score decreasing layers" if decrease
                else f"top-{k} affecting layers")
        title_bold_model(fig, model, what)
        stem = f"top_decrease_layers_{short_name(model)}" if decrease else f"top_layers_{short_name(model)}"
        save(fig, fig_dir / stem, top_layer_table(sub, k, non_affecting_max, direction), show)


def print_top_layer_table(table, k=TOP_K, non_affecting_max=NON_AFFECTING_MAX, direction="any"):
    t = top_layer_table(table, k, non_affecting_max, direction)
    if t.empty:
        return t
    t = t.assign(model=t.model.map(short_name), method=t.method.map(lambda m: METHOD_LABELS.get(m, m)))
    with pd.option_context("display.max_colwidth", None, "display.width", 250):
        print(t[["model", "method", "metric", "top_layers", "non_affecting_layers"]].to_string(index=False))
    return t


def save(fig, stem, data, show=False):
    name = Path(stem).name
    RESULTS.fig(fig, f"{name}.png", dpi=200, facecolor=SURFACE)
    RESULTS.table(data, f"{name}.csv")


LAYER_SEPARATOR = "both"     # "lines": dark vertical line between layers, "bands": alternating
SEPARATOR_COLOR = "#2b2b2b"  # near-black divider lines
BAND_COLOR = "#ecebe6"       # light column shade (every other layer)


def separate_layers(ax, n_layers, mode=LAYER_SEPARATOR):
    """Make each layer's pair of bars read as one cell."""
    if not mode:
        return
    if mode in ("bands", "both"):
        for l in range(1, n_layers, 2):
            ax.axvspan(l - 0.5, l + 0.5, color=BAND_COLOR, zorder=0.2, linewidth=0)
    if mode in ("lines", "both"):
        for b in np.arange(0.5, n_layers - 1, 1.0):
            ax.axvline(b, color=SEPARATOR_COLOR, linewidth=0.9, zorder=1.8)  # above the y-grid (1.5)


METHODS = ["prompt", "steer", "lora"]   # missing ones are skipped
N_DEPTH_BINS = 8                  # figure B: relative-depth bins (8 -> 3.5 / 4 layers each)
CI_Z = 1.96                       # 95% paired CI
OUT = FIG_DIR / "findings"
MODEL_MARKERS = {participant_model_names[0]: "o", participant_model_names[1]: "^"}
THIRD_LABELS = ["First third", "Middle third", "Last third"]
THIRD_COLORS = ["#b9d4f0", "#5a93d6", "#1d4f91"]  # light -> dark = shallow -> deep (ordinal)


def row_scores(path: Path) -> pd.DataFrame:
    """One row per response: trait / coherence averaged over judges (REFUSAL = 0)."""
    df = pd.read_csv(path)
    judges = discover_judges(df)
    out = pd.DataFrame(index=df.index)
    for k in METRICS:
        vals = np.column_stack([df[f"{k}_{j}"].map(parse_score) for j in judges]) if judges else np.full((len(df), 1), np.nan)
        with np.errstate(all="ignore"):
            out[k] = np.nanmean(vals, axis=1)
    key_cols = [c for c in ("question_id", "question", "instruction") if c in df.columns]
    out["key"] = df[key_cols].fillna("").astype(str).agg("||".join, axis=1) if key_cols else df.index.astype(str)
    out["key"] = out["key"] + "#" + out.groupby("key").cumcount().astype(str)   # repeated questions
    return out.set_index("key")


def load_paired(model_names=participant_model_names, methods=METHODS) -> pd.DataFrame:
    """One row per (model, method, layer, metric): paired mean change vs layer_none,
    its 95% CI, n paired rows, and the model's layer count / relative depth."""
    recs = []
    for model in model_names:
        for method in methods:
            folder = Path(CAUSAL_EVAL_DIR_TEMPLATE.format(adapt_method=method, participant_model_name=model))
            ref_path = folder / "layer_none.csv"
            if not ref_path.exists():
                if folder.is_dir():
                    print(f"[skip] {method} / {short_name(model)}: no layer_none.csv")
                continue
            ref = row_scores(ref_path)
            files = {int(f.stem[6:]): f for f in folder.glob("layer_*.csv") if f.stem[6:].isdigit()}
            if not files:
                continue
            n_layers = max(files) + 1
            for layer, f in sorted(files.items()):
                cur = row_scores(f)
                both = ref.join(cur, lsuffix="_ref", rsuffix="_cur", how="inner")
                for k in METRICS:
                    d = (both[f"{k}_cur"] - both[f"{k}_ref"]).dropna()
                    n = len(d)
                    se = d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
                    recs.append({"model": model, "method": method, "layer": layer, "n_layers": n_layers,
                                 "depth": (layer + 0.5) / n_layers, "metric": k, "delta": d.mean() if n else np.nan,
                                 "ci": CI_Z * se, "n": n})
    df = pd.DataFrame(recs)
    if not df.empty:
        df["third"] = np.minimum((df.depth * 3).astype(int), 2)
        df["significant"] = (df.delta.abs() > df.ci) & df.ci.notna()
    return df


def plot_noise(paired, method="lora", show=True):
    d = paired[paired.method == method]
    models = [m for m in participant_model_names if (d.model == m).any()]
    if not models:
        print(f"[noise] no data for {method}")
        return
    fig, axes = plt.subplots(len(models), len(METRICS), figsize=(13, 2.9 * len(models) + 0.7),
                             squeeze=False, facecolor=SURFACE)
    lim = max(5.0, np.nanmax((d.delta.abs() + d.ci.fillna(0)).to_numpy()) * 1.15)
    for r, model in enumerate(models):
        for c, k in enumerate(METRICS):
            ax = axes[r, c]
            g = d[(d.model == model) & (d.metric == k)].sort_values("layer")
            style_axis(ax, y_max=np.ceil(lim / 5) * 5)
            ax.yaxis.set_major_locator(plt.MaxNLocator(7))
            ax.axhspan(-NON_AFFECTING_MAX, NON_AFFECTING_MAX, color=GRID, alpha=0.45, zorder=0.3, linewidth=0)
            sig = g.significant.to_numpy()
            ax.errorbar(g.layer[~sig], g.delta[~sig], yerr=g.ci[~sig], fmt="o", ms=4, color="#9a9890",
                        ecolor="#9a9890", elinewidth=1, capsize=2, zorder=3)
            ax.errorbar(g.layer[sig], g.delta[sig], yerr=g.ci[sig], fmt="o", ms=5, color="#c2410c",
                        ecolor="#c2410c", elinewidth=1.3, capsize=2, zorder=4)
            ax.set_xticks(g.layer)
            ax.tick_params(axis="x", labelsize=7)
            ax.set_xlim(-0.6, g.n_layers.max() - 0.4)
            panel_label(ax, f"{short_name(model)} · {k}")
            if r == len(models) - 1:
                ax.set_xlabel("Layer not adapted", fontsize=9, color=INK_2)
            if c == 0:
                ax.set_ylabel("Δ vs layer_none (points)", fontsize=9, color=INK_2)
    fig.suptitle(f"{METHOD_LABELS.get(method, method)}: single-layer effects with 95% paired CI "
                 f"(orange = CI excludes 0; grey band = ±{NON_AFFECTING_MAX:g} points)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=2.2)
    save(fig, OUT / f"noise_{method}", d, show)


def plot_depth_heatmap(paired, show=True):
    p = paired.copy()
    p["bin"] = np.minimum((p.depth * N_DEPTH_BINS).astype(int), N_DEPTH_BINS - 1)
    rows = [(m, mod) for m in METHODS for mod in participant_model_names
            if ((p.method == m) & (p.model == mod)).any()]
    if not rows:
        return
    fig, axes = plt.subplots(1, len(METRICS), figsize=(13, 0.42 * len(rows) + 1.8), facecolor=SURFACE,
                             sharey=True, layout="constrained")
    vmax = max(5.0, np.nanpercentile(p.delta.abs(), 98))
    norm = TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax)
    out = []
    for ax, k in zip(np.atleast_1d(axes), METRICS):
        grid = np.full((len(rows), N_DEPTH_BINS), np.nan)
        for i, (m, mod) in enumerate(rows):
            g = p[(p.method == m) & (p.model == mod) & (p.metric == k)].groupby("bin").delta.mean()
            grid[i, g.index] = g.values
            out += [{"method": m, "model": mod, "metric": k, "bin": b, "mean_delta": v} for b, v in g.items()]
        im = ax.imshow(grid, cmap="RdBu", norm=norm, aspect="auto")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                v = grid[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.0f}" if abs(v) >= 10 else f"{v:.1f}", ha="center", va="center", fontsize=7,
                            color="white" if abs(v) > vmax * 0.55 else INK)
        ax.set_yticks(range(len(rows)))
        if ax is np.atleast_1d(axes)[0]:
            ax.set_yticklabels([f"{METHOD_LABELS.get(m, m)} · {short_name(mod).split('-Instruct')[0]}"
                                for m, mod in rows], fontsize=8)
        edges = np.linspace(0, 100, N_DEPTH_BINS + 1)
        ax.set_xticks(range(N_DEPTH_BINS))
        ax.set_xticklabels([f"{a:.0f}–{b:.0f}%" for a, b in zip(edges[:-1], edges[1:])], fontsize=7)
        ax.set_xlabel("Relative depth of the layer not adapted", fontsize=9, color=INK_2)
        for i in range(2, len(rows), 2):        # separate methods
            ax.axhline(i - 0.5, color=INK, linewidth=1)
        ax.set_title(k.capitalize(), loc="left", fontsize=10, fontweight="bold", color=INK)
        ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.01)
    cb.set_label("Mean Δ vs layer_none (points)", fontsize=8, color=INK_2)
    fig.suptitle("Change by relative depth (both models on one scale)", x=0.01, ha="left", fontsize=11, color=INK)
    save(fig, OUT / "depth_heatmap", pd.DataFrame(out), show)


def plot_depth_thirds(paired, show=True):
    s = (paired.groupby(["model", "method", "metric", "third"]).delta
         .agg(mean="mean", sd="std", n="count").reset_index())
    methods = [m for m in METHODS if (s.method == m).any()]
    models = [m for m in participant_model_names if (s.model == m).any()]
    fig, axes = plt.subplots(len(models), len(METRICS), figsize=(12, 2.9 * len(models) + 0.8),
                             squeeze=False, facecolor=SURFACE)
    lim = max(5.0, np.nanmax((s["mean"].abs() + s.sd.fillna(0)).to_numpy()) * 1.15)
    w = 0.26
    for r, model in enumerate(models):
        for c, k in enumerate(METRICS):
            ax = axes[r, c]
            style_axis(ax, y_max=np.ceil(lim / 10) * 10)
            ax.yaxis.set_major_locator(plt.MaxNLocator(7))
            for t in range(3):
                g = s[(s.model == model) & (s.metric == k) & (s.third == t)].set_index("method").reindex(methods)
                xs = np.arange(len(methods)) + (t - 1) * w
                ax.bar(xs, g["mean"].fillna(0), width=w * 0.92, color=THIRD_COLORS[t], zorder=2,
                       label=THIRD_LABELS[t] if (r, c) == (0, 0) else None)
                ax.errorbar(xs, g["mean"].fillna(0), yerr=g.sd.fillna(0), fmt="none", ecolor=INK_2,
                            elinewidth=0.8, capsize=2, zorder=3)
            ax.set_xticks(range(len(methods)))
            ax.set_xticklabels([METHOD_LABELS.get(m, m) for m in methods], fontweight="bold", fontsize=9)
            panel_label(ax, f"{short_name(model)} · {k}")
            if c == 0:
                ax.set_ylabel("Mean Δ per layer (points)", fontsize=9, color=INK_2)
    fig.legend(loc="upper right", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.995, 0.995))
    fig.suptitle("Turning off a layer from the first / middle / last third (whiskers = 1 sd across layers)",
                 x=0.01, ha="left", fontsize=11, color=INK, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.2)
    save(fig, OUT / "depth_thirds", s, show)


def print_summary(paired):
    print("\nLayers whose 95% CI excludes 0 (`real` = also outside the ±band). "
          "By chance alone expect ~5% of layers in ci_excl_0 (≈1-2 of 28-32):")
    s = (paired.assign(real=paired.significant & (paired.delta.abs() > NON_AFFECTING_MAX))
         .groupby(["method", "model", "metric"])
         .agg(layers=("layer", "count"), ci_excl_0=("significant", "sum"), real=("real", "sum"),
              max_abs=("delta", lambda x: x.abs().max())).reset_index())
    s["chance"] = (0.05 * s.layers).round(1)
    s["model"] = s.model.map(short_name)
    print(s.round(2).to_string(index=False))
    print(f"\nTop-{TOP_K} decreasing layers in relative depth (%):")
    for (m, k), g in paired.groupby(["method", "metric"]):
        parts = []
        for model, gg in g.groupby("model"):
            top = gg[gg.delta < 0].nsmallest(TOP_K, "delta")
            parts.append(f"{short_name(model)}: " + ", ".join(f"L{int(r.layer)}≈{100 * r.depth:.0f}%" for r in top.itertuples()))
        print(f"  {METHOD_LABELS.get(m, m):14s} {k:9s} | " + " | ".join(parts))


mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
TEXT_WIDTH_IN = 6.3
DELTA_YLABEL = "Δ Score vs. Full Adaptation"      # (b) y-label; layer_none = every layer adapted
BAR_METHOD, BAR_METHOD_LABEL = "steer", "DiffMean"
BAR_METRICS = ["trait", "coherence"]
PANEL_METHOD_LABELS = {**METHOD_LABELS, "steer": "DiffMean"}


def _clean_model(model):
    return model.split("/")[-1].removesuffix("-Instruct")


def _panel_title(subfig, text):
    subfig.suptitle(text, x=0.01, ha="left", fontsize=10, fontweight="bold", color=INK)


MAX_LABELS = 5              # labelled layers per panel
SAME_SCALE_LABEL_MIN = 10   # causal_same_scale.pdf: only layers above this summed change get a label
CLUSTER_PT = 15             # dots closer than this (in points) form a cluster and share one label


def _pick_labels(ax, points, names, px, smallest):
    """The strongest visible effects; of dots that lie close together, only the strongest is labelled."""
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    size = np.abs(points).sum(axis=1)
    at, chosen = ax.transData.transform(points), []
    for i in np.argsort(-size, kind="stable"):
        visible = x0 <= points[i, 0] <= x1 and y0 <= points[i, 1] <= y1
        if len(chosen) == MAX_LABELS or size[i] <= smallest:
            break
        if visible and all(np.hypot(*(at[i] - at[j])) >= CLUSTER_PT * px for j in chosen):
            chosen.append(i)
    return [(names[i], tuple(points[i])) for i in chosen]


def _cross(p, q, a, b):
    """True if the segments p-q and a-b intersect."""
    side = lambda u, v, w: (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0])
    return side(p, q, a) * side(p, q, b) < 0 and side(a, b, p) * side(a, b, q) < 0


def _place_labels(fig, jobs, fontsize=6.5, smallest=NON_AFFECTING_MAX):
    """Write each label at a free spot near its point and connect both with a thin line.

    Needs the final layout, so it runs after the figure is complete. For every label it tries positions
    on growing circles and takes the nearest one that covers no point, no other label and no line."""
    fig.canvas.draw()
    px = fig.dpi / 72                                              # pixels per point
    for ax, points, names in jobs:
        labels = _pick_labels(ax, points, names, px, smallest)
        dots = ax.transData.transform(points)
        area = ax.get_window_extent()
        boxes, lines = [], []
        at = ax.transData.transform([xy for _, xy in labels]) if labels else []
        crowd = [np.sum(np.hypot(*(dots - p).T) < 14 * px) for p in at]
        for i in np.argsort(crowd, kind="stable"):                 # free-standing points first
            text, xy = labels[i]
            p, w, h = at[i], (len(text) * 0.62 * fontsize + 1.5) * px, (fontsize + 1.0) * px
            best = None
            for dist in np.arange(7, 60, 3) * px:
                for ang in np.deg2rad(np.arange(0, 360, 15)):
                    c = p + dist * np.array([np.cos(ang), np.sin(ang)]) + np.array([np.cos(ang) * w / 2, np.sin(ang) * h / 2])
                    box = (c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2)
                    if box[0] < area.x0 or box[2] > area.x1 or box[1] < area.y0 or box[3] > area.y1:
                        continue
                    m = 3.0 * px                                   # marker radius
                    hit = np.sum((dots[:, 0] > box[0] - m) & (dots[:, 0] < box[2] + m)
                                 & (dots[:, 1] > box[1] - m) & (dots[:, 1] < box[3] + m))
                    over = sum(box[0] < b[2] + px and box[2] > b[0] - px and box[1] < b[3] + px and box[3] > b[1] - px for b in boxes)
                    cut = sum(_cross(p, c, a, b) for a, b in lines)
                    through = sum(any(_cross(p, c, u, v) for u, v in (((b[0], b[1]), (b[2], b[3])), ((b[0], b[3]), (b[2], b[1]))))
                                  for b in boxes)
                    cost = 400 * over + 120 * hit + 90 * (cut + through) + dist / px
                    if best is None or cost < best[0]:
                        best = (cost, c, box)
            _, c, box = best
            boxes.append(box)
            lines.append((p, c))
            note = ax.annotate(text, xy, xytext=(c - p) / px, textcoords="offset points", fontsize=fontsize, color=INK,
                               ha="center", va="center", zorder=5,
                               arrowprops=dict(arrowstyle="-", color=INK_2, linewidth=0.5, shrinkA=0, shrinkB=2.2, relpos=(0.5, 0.5)),
                               bbox=dict(boxstyle="square,pad=0.08", facecolor=SURFACE, edgecolor="none", alpha=0.9))
            note.set_in_layout(False)


def _draw_trait_vs_coherence(subfig, paired, same_scale=False):
    """(a) one scatter per method: x = Δ coherence, y = Δ trait, colour = relative depth."""
    w = paired.pivot_table(index=["model", "method", "layer", "n_layers", "depth"], columns="metric",
                           values="delta").reset_index()
    methods = [m for m in METHODS if (w.method == m).any()]
    ncols = len(methods) if len(methods) <= 3 else 2
    nrows = int(np.ceil(len(methods) / ncols))
    axes = subfig.subplots(nrows, ncols, squeeze=False).ravel()
    sc, jobs = None, []
    for ax, m in zip(axes, methods):
        here = w[w.method == m].dropna(subset=["coherence", "trait"])
        points = here[["coherence", "trait"]].to_numpy()
        lim = max(5.0, np.abs(points).max() * 1.12)
        ax.set_facecolor(SURFACE)
        ax.axhspan(-NON_AFFECTING_MAX, NON_AFFECTING_MAX, color=GRID, alpha=0.35, linewidth=0, zorder=0)
        ax.axvspan(-NON_AFFECTING_MAX, NON_AFFECTING_MAX, color=GRID, alpha=0.35, linewidth=0, zorder=0)
        ax.axhline(0, color=INK_2, linewidth=0.6)
        ax.axvline(0, color=INK_2, linewidth=0.6)
        ax.plot([-lim, lim], [-lim, lim], color=GRID, linestyle="--", linewidth=0.6)
        for model in participant_model_names:
            g = w[(w.method == m) & (w.model == model)]
            sc = ax.scatter(g.coherence, g.trait, c=(g.layer + 1) / g.n_layers, cmap="viridis", vmin=0, vmax=1, s=16,
                            marker=MODEL_MARKERS.get(model, "o"), edgecolor="white", linewidth=0.4, zorder=3)
        ax.set_xlim(-lim, lim * 0.3)
        ax.set_ylim(-lim, lim * 0.3)
        if same_scale:                                             # one range for all panels, no dot left out
            every = w[["coherence", "trait"]].to_numpy()
            lo, hi = np.nanmin(every), np.nanmax(every)
            pad = 0.07 * (hi - lo)
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_xticks([-100, -50, 0, 50])
            ax.set_yticks([-100, -50, 0, 50])
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(lo - pad, hi + pad)
            ax.axline((0, 0), slope=1, color=GRID, linestyle="--", linewidth=0.6, zorder=0.5)
        outside = 0 if same_scale else int((points > lim * 0.3).any(axis=1).sum())
        if outside:
            print(f"{METHOD_LABELS[m]}: {outside} of {len(points)} layers lie beyond the axis range of panel (a)")
        jobs.append((ax, points, [f"L{int(l) + 1}" for l in here.layer]))
        ax.set_title(PANEL_METHOD_LABELS.get(m, m), fontsize=9, fontweight="bold", loc="left")
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    for i, ax in enumerate(axes):
        if i >= len(methods):
            ax.set_visible(False)
            continue
        if i // ncols == nrows - 1 or i + ncols >= len(methods):
            ax.set_xlabel("Δ Coherence", fontsize=8, color=INK_2)
        if i % ncols == 0:
            ax.set_ylabel("Δ Trait", fontsize=8, color=INK_2)

    shown = [a for a in axes if a.get_visible()]
    cb = subfig.colorbar(sc, ax=shown, shrink=0.85, pad=0.02, aspect=30)
    cb.set_label("Layer Position (ℓ/L)", fontsize=7, color=INK_2)
    cb.ax.tick_params(labelsize=7)
    handles = [plt.Line2D([], [], marker=MODEL_MARKERS[mm], linestyle="", color=INK_2, markersize=5,
                          label=_clean_model(mm)) for mm in participant_model_names]
    subfig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=8)
    return jobs


def _draw_diffmean_bars(subfig, table):
    """(b) DiffMean only: per layer, Δ trait and Δ coherence bars (+ trend lines), one row per model."""
    table = table[table.method == BAR_METHOD]
    models = [m for m in participant_model_names if (table.model == m).any()]
    axes = subfig.subplots(len(models), 1, squeeze=False)[:, 0]
    width = 0.38
    offsets = {"trait": -width / 2, "coherence": width / 2}
    for r, (ax, model) in enumerate(zip(axes, models)):
        sub = table[table.model == model]
        n_layers = int(sub.layer.max()) + 1
        layers = np.arange(n_layers)
        style_axis(ax)
        d = sub.set_index("layer").reindex(layers)
        missing = np.ones(n_layers, dtype=bool)
        for k in BAR_METRICS:
            vals = d[f"delta_{k}"].to_numpy(dtype=float)
            missing &= np.isnan(vals)
            xs = layers + offsets[k]
            shown = np.clip(vals, -Y_LIM, Y_LIM)
            ax.bar(xs, np.nan_to_num(shown), width=width * 0.86, color=METRIC_COLORS[k],
                   zorder=2, linewidth=0, alpha=0.85)
            for x, v in zip(xs, vals):
                mark_clipped(ax, x, v, width)
            ax.plot(xs, shown, color=METRIC_COLORS[k], linewidth=1.2, zorder=4, marker="o",
                    markersize=2.2, markeredgecolor=SURFACE, markeredgewidth=0.5)
        mark_unscored(ax, layers[missing])
        separate_layers(ax, n_layers)
        ax.set_title(_clean_model(model), fontsize=9, fontweight="bold", loc="left")
        ax.set_ylabel(DELTA_YLABEL, fontsize=8, color=INK_2)
        ax.set_xticks(layers, layers + 1)
        ax.set_xlim(-0.5, n_layers - 0.5)
        ax.tick_params(axis="x", labelsize=6.5)
        ax.tick_params(axis="y", labelsize=7)
        if r == len(models) - 1:
            ax.set_xlabel("Layer Not Adapted", fontsize=8, color=INK_2)
    handles = [Patch(color=METRIC_COLORS[k], label=METRIC_LABELS[k]) for k in BAR_METRICS]
    subfig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=8)


def plot_causal_combined(paired=None, table=None, out="causal.pdf", same_scale=False):
    paired = load_paired() if paired is None else paired
    table = load_causal_table(participant_model_names, [BAR_METHOD]) if table is None else table

    n_methods = sum((paired.method == m).any() for m in METHODS)
    a_rows = 1 if n_methods <= 3 else int(np.ceil(n_methods / 2))
    n_models = table[table.method == BAR_METHOD].model.nunique()
    h_a = 2.0 * a_rows + 0.7
    h_b = 1.9 * n_models + 0.6

    fig = plt.figure(figsize=(TEXT_WIDTH_IN, h_a + h_b), layout="constrained", facecolor=SURFACE)
    sub_a, sub_b = fig.subfigures(2, 1, height_ratios=[h_a, h_b], hspace=0.03)
    for s in (sub_a, sub_b):
        s.set_facecolor(SURFACE)

    _panel_title(sub_a, "(a) Per-Layer Trait vs. Coherence Change")
    jobs = _draw_trait_vs_coherence(sub_a, paired, same_scale)

    _panel_title(sub_b, f"(b) {BAR_METHOD_LABEL}: Per-Layer Trait and Coherence Change")
    _draw_diffmean_bars(sub_b, table)

    _place_labels(fig, jobs, smallest=SAME_SCALE_LABEL_MIN if same_scale else NON_AFFECTING_MAX)
    RESULTS.fig(fig, out, paper=True, facecolor=fig.get_facecolor())


def check_reference(table):
    """An effect is only readable if the fully adapted model writes coherent text."""
    bad = []
    for (model, method), g in table.groupby(["model", "method"]):
        t, c = g.none_trait.iloc[0], g.none_coherence.iloc[0]
        flag = c < MIN_COHERENCE
        print(f"{METHOD_LABELS[method]:9s} {short_name(model):24s} all layers adapted: trait {t:5.1f}, coherence {c:5.1f}"
              + ("   *** NOT INTERPRETABLE: incoherent text" if flag else ""))
        if flag:
            bad.append((model, method))
    return bad


def main():
    table, paired = load_causal_table(), load_paired()
    want = {(m, a): n for m, n in zip(participant_model_names, (28, 32)) for a in causal_adapt_methods}
    have = table.groupby(["model", "method"]).size().to_dict()
    missing = {k: (have.get(k, 0), n) for k, n in want.items() if have.get(k, 0) != n}
    if missing:
        raise SystemExit(f"incomplete sweep (scored, expected): {missing}")
    check_reference(table)
    plot_causal_combined(paired, table)
    plot_causal_combined(paired, table, "causal_same_scale.pdf", same_scale=True)
    summary = layer_summary(table)
    plot_bars_by_layer(table, show=False)
    plot_avg_by_method(summary, show=False)
    plot_avg_by_metric(summary, show=False)
    plot_top_layers(table, show=False)
    for m in METHODS:
        plot_noise(paired, m, show=False)
    plot_depth_heatmap(paired, show=False)
    plot_depth_thirds(paired, show=False)
    num = table.assign(layer=table.layer + 1)[["model", "method", "layer", "trait", "coherence", "none_trait",
                                               "none_coherence", "delta_trait", "delta_coherence"]]
    RESULTS.table(num.round(2), "numbers_rq2.csv", paper=True)
    for (model, method), g in num.groupby(["model", "method"]):
        for k in METRICS:
            top = g.nsmallest(5, f"delta_{k}")
            print(f"{METHOD_LABELS[method]:9s} {short_name(model):24s} {k:9s} largest drops: "
                  + ", ".join(f"L{r.layer} {getattr(r, 'delta_' + k):+.1f}" for r in top.itertuples()))


if __name__ == "__main__":
    main()
