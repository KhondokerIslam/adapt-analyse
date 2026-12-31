"""RQ1 figures: distance and cosine to Base, participation ratio and effective rank.

Plot code: final cell 53 of activation_delta.ipynb and cell 21 of advance.ipynb.
Report figures: activation_deltas.pdf, activation_cosine.pdf, pr_er_two_panels.pdf

Zero-score responses of the adapted methods are excluded from (a) and (b) of the delta and
cosine figures, as the report states. The old notebook excluded them only in (b).

The dashed grey line of the cosine figure is the similarity of unrelated Base hidden states
(compute_cosine_baseline.py).
"""
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors import safe_open

from plot_common import METHODS as _METHODS, MODEL_NAMES, Results

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("rq1")
RESULTS = Results("rq1")
METHODS = list(_METHODS)
ACTIVE_ADAPT_METHODS = ["prompt", "steer", "lora"]
TEXT_WIDTH_IN = 6.3
LEGEND_RENAME = {"base": "Base", "prompt": "Prompt", "steer": "DiffMean", "lora": "LoRA"}
mpl.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.title_fontsize": 8,
})


def load_deltas(model, method):
    """(safetensors, metadata, usable row indices) of method vs. Base."""
    folder = Path("evil") / method / model / "activation_vs_base"
    meta = pd.read_csv(folder / "metadata.csv")
    rows = [i for i, s in enumerate(meta["normalized_score"]) if s != 0]
    logger.info(f"[{model.split('/')[-1]} | {method}] {len(rows)} of {len(meta)} responses show the trait")
    return folder / "hidden_states.safetensors", meta, rows


def row_mean(path, rows, key):
    """Eq. 4.2: mean over positions per response, then over responses."""
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return torch.stack([f.get_tensor(f"{key}_{i}").to(torch.float64).mean(dim=1) for i in rows]).mean(dim=0).numpy()


BASELINE_LABEL = "Unrelated Base pairs"


class Baseline:
    """Cosine of Base responses to different questions, aggregated like the methods."""

    def __init__(self, model):
        folder = Path("evil/base") / model / "unrelated_pairs"
        if not (folder / "cosine.safetensors").is_file():
            raise SystemExit(f"{folder} is missing. Run compute_cosine_baseline.py for {model} first.")
        with safe_open(str(folder / "cosine.safetensors"), framework="pt", device="cpu") as f:
            self.cos = f.get_tensor("cosine").to(torch.float64)          # (layers, pairs, positions)
        self.pairs = pd.read_csv(folder / "pairs.csv")

    def line(self):
        """Mean over positions per pair, then over pairs."""
        return self.cos.nanmean(dim=2).mean(dim=1).numpy()

    def spread(self):
        """Standard deviation of the per-pair means."""
        return self.cos.nanmean(dim=2).std(dim=1).numpy()

    def rest(self, cutoff):
        """All positions >= cutoff, every token weighted equally."""
        x = self.cos[:, :, cutoff:]
        return x.flatten(1).nanmean(dim=1).numpy() if x.shape[2] else np.full(x.shape[0], np.nan)

    def matched(self, path, meta, rows):
        """Check: the same questions and the same number of positions as the pairs of one method."""
        per_response = []
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for i in rows:
                q, n = meta["question"][i], f.get_slice(f"delta_cosine_{i}").get_shape()[1]
                has = ((self.pairs["question_a"] == q) | (self.pairs["question_b"] == q)).to_numpy()
                if has.any():
                    per_response.append(self.cos[:, torch.from_numpy(has), :n].nanmean(dim=2).mean(dim=1))
        return torch.stack(per_response).mean(dim=0).numpy()


ABSOLUTE_POSITION_CUTOFF = 100  # individual lines for positions 0..cutoff-1, then one "{cutoff}-rest" line


def _absolute_position_labels(cutoff: int) -> list:
    return [str(i) for i in range(cutoff)] + [f"{cutoff}-rest"]


def calculate_absolute_position_stats(
    safetensors_path: Path,
    metadata: pd.DataFrame,
    key_prefix: str,
    cutoff: int = ABSOLUTE_POSITION_CUTOFF,
) -> dict:
    """
    For tensors named f"{key_prefix}_{i}" with shape (num_layers, num_tokens):
    computes, per layer, the mean and std across responses (excluding
    normalized_score == 0) for:
      - each individual absolute token position 0, 1, ..., cutoff-1
        (only responses long enough to have that position contribute)
      - a single pooled "{cutoff}-rest" bucket covering every token at
        position >= cutoff, across all responses

    Returns {label: {"mean": (num_layers,), "std": (num_layers,)}}, where
    label is one of _absolute_position_labels(cutoff).
    """
    scores = metadata["normalized_score"].to_numpy()
    bucket_labels = _absolute_position_labels(cutoff)
    n_buckets = cutoff + 1  # 0..cutoff-1 individually, plus the "rest" bucket at index `cutoff`

    bucket_sum = None
    bucket_sumsq = None
    bucket_count = None
    n_skipped = 0

    with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
        for i in range(len(metadata)):
            if scores[i] == 0:
                n_skipped += 1
                continue

            x = f.get_tensor(f"{key_prefix}_{i}").to(torch.float64)  # (layers, tokens)
            num_layers, num_tokens = x.shape

            if bucket_sum is None:
                bucket_sum = torch.zeros(n_buckets, num_layers, dtype=torch.float64)
                bucket_sumsq = torch.zeros(n_buckets, num_layers, dtype=torch.float64)
                bucket_count = torch.zeros(n_buckets, dtype=torch.float64)

            # positions 0..cutoff-1 map to themselves; anything >= cutoff maps to bucket `cutoff`
            bucket_ids = torch.arange(num_tokens).clamp(max=cutoff)  # (tokens,)

            xt = x.T  # (tokens, layers), so index_add_ can scatter over the bucket dim
            bucket_sum.index_add_(0, bucket_ids, xt)
            bucket_sumsq.index_add_(0, bucket_ids, xt ** 2)
            bucket_count += torch.bincount(bucket_ids, minlength=n_buckets).to(torch.float64)

    if n_skipped:
        logger.info(f"[{key_prefix}] Skipped {n_skipped} row(s) with normalized_score == 0.")

    if bucket_sum is None:
        raise ValueError(f"[{key_prefix}] All rows had normalized_score == 0; nothing to compute.")

    results = {}
    for b, name in enumerate(bucket_labels):
        count = bucket_count[b]
        if count == 0:
            logger.warning(f"[{key_prefix}] Position '{name}' had no tokens; filling with NaN.")
            mean = torch.full((bucket_sum.shape[1],), float("nan"), dtype=torch.float64)
            std = mean.clone()
        else:
            mean = bucket_sum[b] / count
            var = (bucket_sumsq[b] / count - mean ** 2).clamp(min=0)
            std = var.sqrt()
        results[name] = {"mean": mean.numpy(), "std": std.numpy()}

    return results


def _plot_position_lines(ax, stats_by_method: dict, cutoff: int):
    """Thin lines: positions 0..cutoff-1, light (early) to dark (late) in the hue of the method.
    Thick line: all later positions. The methods are drawn position by position, so that neither
    of them covers the other completely."""
    labels = _absolute_position_labels(cutoff)
    for i, name in enumerate(labels[:-1]):
        for method, stats in stats_by_method.items():
            st = METHOD_STYLES[method]
            ax.plot(stats[name]["mean"], color=method_cmap(method)(i / max(cutoff - 1, 1)), lw=0.8,
                    ls=st["linestyle"], alpha=0.7)
    for method, stats in stats_by_method.items():
        st = METHOD_STYLES[method]
        ax.plot(stats[labels[-1]]["mean"], color=st["color"], lw=2.4, ls=st["linestyle"], zorder=5,
                path_effects=[pe.Stroke(linewidth=4.2, foreground="white"), pe.Normal()])


OVERLAY_PAIRS = [("steer", "prompt"), ("lora", "prompt")]
# hues as in panel (a); ramp = early to late position, color = positions >= cutoff
METHOD_STYLES = {
    "prompt": dict(ramp=("#9cc3e6", "#1f77b4"), color="#0b3566", linestyle="--"),
    "steer":  dict(ramp=("#ffc48a", "#f0760a"), color="#8f3200", linestyle="-"),
    "lora":   dict(ramp=("#9fd69f", "#2ca02c"), color="#0a5226", linestyle="-"),
}


def method_cmap(method):
    return mpl.colors.LinearSegmentedColormap.from_list(method, METHOD_STYLES[method]["ramp"])


LAYER_TICK_STEP = 4
METRIC_CONFIG = {
    "magnitude": dict(
        stats_key="delta_magnitude",
        mean_ylabel="Euclidean Distance to Base", pos_ylabel="Mean Delta Magnitude",
        mean_ylim=None, pos_ylim=None,
        title_a="(a) Mean activation distance to base per layer",
        title_b="(b) Per-token-position activation delta magnitude",
        out="activation_deltas.pdf",
    ),
    "cosine": dict(
        stats_key="delta_cosine",
        mean_ylabel="Cosine Similarity", pos_ylabel="Cosine Similarity",
        mean_ylim=(-0.25, 0.75), pos_ylim=(-0.25, 1.0),
        title_a="(a) Mean cosine similarity to base per layer",
        title_b="(b) Per-token-position cosine similarity to base",
        out="activation_cosine.pdf",
    ),
}


def clean(model):
    return model.split("/")[-1].removesuffix("-Instruct")


def rename(method):
    return LEGEND_RENAME.get(method, method)


def style_axes(ax, num_layers, ylim=None):
    if num_layers > 0:
        ax.set_xlim(0, num_layers - 1)
    ax.xaxis.set_major_locator(MultipleLocator(LAYER_TICK_STEP))
    if ylim is not None:
        ax.set_ylim(*ylim)
        ax.set_yticks(np.arange(ylim[0], ylim[1] + 1e-9, 0.25))
    ax.grid(True, linestyle="--", alpha=0.5)


def draw_mean_panel(subfig, results, cfg, baselines=None):
    models = [m for m in MODEL_NAMES if m in results]
    if not models:
        subfig.text(0.5, 0.5, "No data", ha="center", va="center")
        return
    axes = subfig.subplots(1, len(models), squeeze=False)[0]
    palette = globals().get("ADAPT_METHOD_PALETTE", {})
    tab = plt.get_cmap("tab10")

    legend = {}
    for ax, model in zip(axes, models):
        n_layers = 0
        for method, values in results[model].items():
            i = ACTIVE_ADAPT_METHODS.index(method)
            line, = ax.plot(np.arange(len(values)), values, lw=1.6,
                            color=palette.get(method, tab(i % 10)))
            legend.setdefault(rename(method), line)
            n_layers = max(n_layers, len(values))
        if baselines:
            line, = ax.plot(np.arange(len(baselines[model])), baselines[model], lw=1.4, ls="--", color="#555555", zorder=3)
            legend.setdefault(BASELINE_LABEL, line)
        ax.set_title(clean(model), fontweight="bold")
        ax.set_xlabel("Layer Index")
        style_axes(ax, n_layers, cfg["mean_ylim"])
    axes[0].set_ylabel(cfg["mean_ylabel"])

    if BASELINE_LABEL in legend:                                 # last entry
        legend[BASELINE_LABEL] = legend.pop(BASELINE_LABEL)
    subfig.legend(legend.values(), legend.keys(), title="Adaptation Method",
                  loc="outside lower center", ncol=min(len(legend), 6), frameon=False)


def draw_position_panel(subfig, results, cfg, cutoff=ABSOLUTE_POSITION_CUTOFF):
    models = [m for m in MODEL_NAMES if results.get(m)]
    if not models:
        subfig.text(0.5, 0.5, "No data", ha="center", va="center")
        return
    plots, scales = subfig.subfigures(2, 1, height_ratios=[2.2 * len(OVERLAY_PAIRS), 1.0])
    axes = plots.subplots(len(OVERLAY_PAIRS), len(models), squeeze=False)
    keys = scales.subplots(1, 3)

    for r, pair in enumerate(OVERLAY_PAIRS):
        pair_label = " vs. ".join(rename(m) for m in pair)
        for c, model in enumerate(models):
            ax = axes[r, c]
            shown = {m: results[model][m] for m in pair if m in results[model]}
            _plot_position_lines(ax, shown, cutoff)
            n_layers = max((len(s["0"]["mean"]) for s in shown.values()), default=0)
            ax.set_title(f"{clean(model)}: {pair_label}", fontweight="bold")
            style_axes(ax, n_layers, cfg["pos_ylim"])
            if r == len(OVERLAY_PAIRS) - 1:
                ax.set_xlabel("Layer Index")
            if c == 0:
                ax.set_ylabel(cfg["pos_ylabel"])

    methods = [m for m in ACTIVE_ADAPT_METHODS if any(m in pair for pair in OVERLAY_PAIRS)]
    for k, m in enumerate(methods):                              # one scale per method, side by side
        sm = plt.cm.ScalarMappable(cmap=method_cmap(m), norm=plt.Normalize(vmin=0, vmax=cutoff - 1))
        cbar = keys[k].figure.colorbar(sm, cax=keys[k], orientation="horizontal")
        cbar.set_ticks([0, cutoff // 2, cutoff - 1])
        cbar.outline.set_linewidth(0.5)
        keys[k].set_box_aspect(0.07)
        keys[k].set_title(rename(m), fontsize=8)
        keys[k].set_xlabel("Token Position", fontsize=8)
    handles = [Line2D([0], [0], lw=2.4, color=METHOD_STYLES[m]["color"], ls=METHOD_STYLES[m]["linestyle"],
                      label=f"{rename(m)} (≥{cutoff} tokens avg)") for m in methods]
    subfig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False)


def widen(ylim, values):
    """The axis limits of the report, extended in steps of 0.25 if the data would be cut off."""
    v = np.concatenate([np.ravel(x) for x in values]) if values else np.array([0.0])
    return (min(ylim[0], np.floor(np.nanmin(v) / 0.25) * 0.25), max(ylim[1], np.ceil(np.nanmax(v) / 0.25) * 0.25))


def make_figure(metric):
    cfg = dict(METRIC_CONFIG[metric])
    mean_results, pos_results, table = {}, {}, []
    baselines, check = ({}, []) if metric == "cosine" else (None, None)
    for model in MODEL_NAMES:
        if metric == "cosine":
            base = Baseline(model)
            baselines[model], sd, base_rest = base.line(), base.spread(), base.rest(ABSOLUTE_POSITION_CUTOFF)
        mean_results[model], pos_results[model] = {}, {}
        for method in ACTIVE_ADAPT_METHODS:
            path, meta, rows = load_deltas(model, method)
            if not rows:
                print(f"*** {method} / {model}: no response shows the trait, so it has no line in this figure")
                continue
            mean_results[model][method] = row_mean(path, rows, cfg["stats_key"])
            pos_results[model][method] = calculate_absolute_position_stats(path, meta, cfg["stats_key"])
            rest = pos_results[model][method][f"{ABSOLUTE_POSITION_CUTOFF}-rest"]["mean"]
            table += [{"model": model, "method": method, "layer": l, "n_responses": len(rows), "mean": v,
                       "positions_100_plus": r} for l, (v, r) in enumerate(zip(mean_results[model][method], rest))]
            if metric == "cosine":
                matched = base.matched(path, meta, rows)
                check += [{"model": model, "method": method, "layer": l, "cosine": v, "baseline": b, "baseline_sd": s,
                           "cosine_minus_baseline": v - b, "baseline_same_length": m, "cosine_minus_same_length": v - m,
                           "cosine_100_plus": r, "baseline_100_plus": br}
                          for l, (v, b, s, m, r, br) in enumerate(zip(mean_results[model][method], baselines[model], sd,
                                                                      matched, rest, base_rest))]

    if cfg["mean_ylim"] is not None:
        cfg["mean_ylim"] = widen(cfg["mean_ylim"], [v for r in mean_results.values() for v in r.values()] + list(baselines.values()))
        cfg["pos_ylim"] = widen(cfg["pos_ylim"], [b["mean"] for r in pos_results.values() for s in r.values() for b in s.values()])

    h_a, h_b = 2.4 + 0.5, 2.2 * len(OVERLAY_PAIRS) + 1.35
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, h_a + h_b), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[h_a, h_b], hspace=0.03)
    top.suptitle(cfg["title_a"], x=0.01, ha="left", fontsize=10, fontweight="bold")
    draw_mean_panel(top, mean_results, cfg, baselines)
    bottom.suptitle(cfg["title_b"], x=0.01, ha="left", fontsize=10, fontweight="bold")
    draw_position_panel(bottom, pos_results, cfg)
    RESULTS.fig(fig, cfg["out"], paper=True)

    fig = plt.figure(figsize=(TEXT_WIDTH_IN, h_a), layout="constrained")
    draw_mean_panel(fig, mean_results, cfg, baselines)
    RESULTS.fig(fig, f"{metric}_mean_per_layer.png", dpi=200)
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, h_b), layout="constrained")
    draw_position_panel(fig, pos_results, cfg)
    RESULTS.fig(fig, f"{metric}_per_position.png", dpi=200)
    if check:
        check = pd.DataFrame(check)
        RESULTS.table(check.round(4), "numbers_rq1_cosine_baseline.csv", paper=True)
        gap = (check["baseline_same_length"] - check["baseline"]).abs().groupby([check["model"], check["method"]]).max()
        print("Largest change of the baseline if it uses the questions and lengths of each method:")
        print(gap.round(3).to_string())
    return pd.DataFrame(table).assign(metric=metric)


# ====================================================================== PR and ER
METRIC_INFO = {"pr": ("Participation Ratio (PR)", "#2a78d6"), "er": ("Effective Rank (ER)", "#eb6834")}
SPECTRAL_NAMES = {"steer": "diffmean"}


def display_name(method):
    return SPECTRAL_NAMES.get(method, method)


class SpectralStore:
    """{metric}.csv of every method and model, as written by er.py / pr.py."""

    def table(self, metric):
        out = []
        for model in MODEL_NAMES:
            for m in METHODS:
                t = pd.read_csv(f"evil/{m}/{model}/spectral/{metric}.csv")
                t["adapt"], t["model"] = m, model
                out.append(t)
        return pd.concat(out, ignore_index=True)


def summarize(store: SpectralStore, metrics=("pr", "er"), scope="pooled", layer="mean") -> pd.DataFrame:
    '''One row per (model, adapt): the chosen layer's (or the layer-mean) value of each metric,
    plus n_samples and max_dim so the sample-size ceiling stays visible.'''
    out = None
    for metric in metrics:
        t = store.table(metric)
        t = t[t["scope"] == scope]
        per_layer = (t.groupby(["model", "adapt", "layer"])
                      .agg(value=(metric, "mean"), n_samples=("n_samples", "mean"), max_dim=("max_dim", "mean"))
                      .reset_index())
        if layer == "mean":
            s = per_layer.groupby(["model", "adapt"]).agg(
                value=("value", "mean"), n_samples=("n_samples", "mean"), max_dim=("max_dim", "mean"))
        else:
            pick = per_layer.groupby(["model", "adapt"])["layer"].transform("max") if layer == "last" else layer
            s = per_layer[per_layer["layer"] == pick].set_index(["model", "adapt"])[["value", "n_samples", "max_dim"]]
        s = s.rename(columns={"value": metric})
        out = s if out is None else out.join(s[[metric]], how="outer")
    out = out.reset_index()
    order = {m: i for i, m in enumerate(METHODS)}
    return out.sort_values(["model", "adapt"], key=lambda c: c.map(order) if c.name == "adapt" else c).reset_index(drop=True)


def plot_pr_er(summary: pd.DataFrame, scope="pooled", layer="mean", save=True):
    models = [m for m in MODEL_NAMES if m in set(summary["model"])]
    fig, axes = plt.subplots(1, len(models), figsize=(7.5 * len(models), 5.6), squeeze=False, layout="constrained")
    width = 0.38
    for ax, model in zip(axes[0], models):
        s = summary[summary["model"] == model]
        x = np.arange(len(s))
        ax.bar(x - width / 2, s["pr"], width, color=PR_COLOR, edgecolor="white", linewidth=1.5,
               label="PR (participation ratio)", zorder=3)
        ax.bar(x + width / 2, s["er"], width, color=ER_COLOR, edgecolor="white", linewidth=1.5,
               label="ER (effective rank)", zorder=3)
        ax.set_xticks(x, [display_name(a) for a in s["adapt"]], fontsize=10)
        ax.set_title(model, fontsize=13, fontweight="bold", pad=20)
        n = s["n_samples"].round().astype(int)
        n_txt = f"n = {n.min()} samples per value" if n.nunique() == 1 else f"n = {n.min()}-{n.max()} samples per value"
        ax.text(0.5, 1.01, n_txt, transform=ax.transAxes, ha="center", va="bottom", fontsize=9.5, color="#555555")
        ax.set_ylabel("Number of principal directions", fontsize=11)
        ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.4, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(0, max(s["er"].max(), s["pr"].max()) * 1.12)
    handles, labels = axes[0][0].get_legend_handles_labels()
    where = "mean over layers" if layer == "mean" else f"layer {layer}"
    fig.suptitle(f"Participation Ratio (PR) and Effective Rank (ER) per Method\n",
                 fontsize=15)    
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, fontsize=11)
    if save:
        RESULTS.fig(fig, f"pr_er_{scope}_{layer}.png", dpi=150)


PR_COLOR, ER_COLOR = "#2a78d6", "#eb6834"
METHOD_STYLE = {
    "base": dict(color="#555555", ls="--", lw=2.0),
    "prompt": dict(color="#2a78d6", ls="-", lw=2.0),
    "steer": dict(color="#eb6834", ls="-", lw=2.0),
    "lora": dict(color="#eda100", ls="-", lw=2.0),
}


def per_layer(store: SpectralStore, metric="pr", scope="pooled") -> pd.DataFrame:
    '''One row per (model, adapt, layer): the metric (averaged over responses for the row scope,
    over positions for the position scope), with n_samples and max_dim.'''
    t = store.table(metric)
    t = t[t["scope"] == scope]
    return (t.groupby(["model", "adapt", "layer"])
             .agg(value=(metric, "mean"), n_samples=("n_samples", "mean"), max_dim=("max_dim", "mean"))
             .reset_index())


def plot_per_layer(store: SpectralStore, metrics=("pr", "er"), scope="pooled", mark_extremes=True,
                   skip_layers=(0,), save=True):
    '''Rows = metrics (own y-scale each), columns = models, one line per method across layers.
    Triangles mark each method's highest (▲) and lowest (▼) layer, ignoring skip_layers
    (default: layer 0, the embedding output); the lines still show every layer.'''
    data = {m: per_layer(store, m, scope) for m in metrics}
    models = [m for m in MODEL_NAMES if any(m in set(d["model"]) for d in data.values())]
    fig, axes = plt.subplots(len(metrics), len(models), figsize=(8 * len(models), 3.6 * len(metrics) + 1),
                             squeeze=False, sharex="col", layout="constrained")
    for c, model in enumerate(models):
        for r, metric in enumerate(metrics):
            ax = axes[r][c]
            d = data[metric][data[metric]["model"] == model]
            for adapt in METHODS:
                g = d[d["adapt"] == adapt].sort_values("layer")
                if g.empty:
                    continue
                st = METHOD_STYLE.get(adapt, dict(color="#888888", ls="-", lw=2.0))
                ax.plot(g["layer"], g["value"], color=st["color"], linestyle=st["ls"], linewidth=st["lw"],
                        label=display_name(adapt), zorder=3 if adapt != "base" else 2)
                if mark_extremes:
                    ge = g[~g["layer"].isin(skip_layers)]
                    hi, lo = ge.loc[ge["value"].idxmax()], ge.loc[ge["value"].idxmin()]
                    ax.plot(hi["layer"], hi["value"], marker="^", ms=9, color=st["color"],
                            markeredgecolor="white", markeredgewidth=1.2, linestyle="none", zorder=4)
                    ax.plot(lo["layer"], lo["value"], marker="v", ms=9, color=st["color"],
                            markeredgecolor="white", markeredgewidth=1.2, linestyle="none", zorder=4)
            label = METRIC_INFO.get(metric, (metric,))[0]
            ax.set_ylabel(label, fontsize=11, fontweight="bold")
            ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.4)
            ax.spines[["top", "right"]].set_visible(False)
            n_layers = int(d["layer"].max()) + 1 if not d.empty else 0
            ax.set_xlim(-0.4, max(n_layers - 1, 1) + 0.4)
            ax.set_xticks(range(n_layers))
            ax.tick_params(axis="x", labelsize=8, rotation=45 if n_layers > 20 else 0)
            if r == 0:
                n = d["n_samples"].round().astype(int)
                n_txt = (f"n = {n.min()} samples per value" if n.nunique() == 1
                         else f"n = {n.min()}-{n.max()} samples per value")
                ax.set_title(f"{model}\n", fontsize=13, fontweight="bold")
                ax.text(0.5, 1.02, n_txt, transform=ax.transAxes, ha="center", va="bottom",
                        fontsize=9.5, color="#555555")
            if r == len(metrics) - 1:
                ax.set_xlabel("Layer index", fontsize=11, fontweight="bold")
    handles, labels = axes[0][0].get_legend_handles_labels()
    if mark_extremes:
        from matplotlib.lines import Line2D
        handles += [Line2D([0], [0], marker="^", color="#444444", linestyle="none", ms=9, label="highest layer"),
                    Line2D([0], [0], marker="v", color="#444444", linestyle="none", ms=9, label="lowest layer")]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=11)
    names = " and ".join(METRIC_INFO.get(m, (m,))[0] for m in metrics)
    skipped = f"; ▲/▼ ignore layer {', '.join(map(str, skip_layers))}" if mark_extremes and skip_layers else ""
    # fig.suptitle(f"{names} per Layer\n({scope} scope{skipped})", fontsize=15)
    fig.suptitle(f"{names} per Layer\n", fontsize=15)
    if save:
        RESULTS.fig(fig, f"per_layer_{'_'.join(metrics)}_{scope}.png", dpi=150)


def plot_layer_bars(store: SpectralStore, adapt="steer", model="Qwen/Qwen2.5-7B-Instruct", metrics=("pr", "er"),
                    scope="pooled", show_values=True, value_fmt="%.1f", save=True):
    '''One method, one model: a bar per layer, one row per metric (own y-scale each), values on top.'''
    fig, axes = plt.subplots(len(metrics), 1, figsize=(14, 3.4 * len(metrics) + 1), squeeze=False,
                             sharex=True, layout="constrained")
    n_txt = ""
    for ax, metric in zip(axes[:, 0], metrics):
        d = per_layer(store, metric, scope)
        d = d[(d["model"] == model) & (d["adapt"] == adapt)].sort_values("layer")
        if d.empty:
            raise ValueError(f"no {metric} values for {adapt} / {model} ({scope} scope)")
        label, color = METRIC_INFO.get(metric, (metric, "#2a78d6"))
        bars = ax.bar(d["layer"], d["value"], 0.75, color=color, edgecolor="white", linewidth=1.0, zorder=3)
        if show_values:
            ax.bar_label(bars, fmt=value_fmt, rotation=90, fontsize=8, padding=3, color="#333333")
        ax.set_ylabel(label, fontsize=11, fontweight="bold")
        ax.set_ylim(0, d["value"].max() * (1.22 if show_values else 1.08))
        ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.4, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        n_layers = int(d["layer"].max()) + 1
        ax.set_xlim(-0.6, n_layers - 0.4)
        ax.set_xticks(range(n_layers))
        ax.tick_params(axis="x", labelsize=9)
        n = d["n_samples"].round().astype(int)
        n_txt = f"n = {n.min()} samples per value" if n.nunique() == 1 else f"n = {n.min()}-{n.max()} samples per value"
    axes[-1, 0].set_xlabel("Layer index", fontsize=11, fontweight="bold")
    names = " and ".join(METRIC_INFO.get(m, (m,))[0] for m in metrics)
    # fig.suptitle(f"{_bold(display_name(adapt))} · {model}: {names} per Layer\n({scope} scope; {n_txt})", fontsize=14)
    fig.suptitle(f"{_bold(display_name(adapt))} · {model}: {names} per Layer", fontsize=14)
    if save:
        RESULTS.fig(fig, f"layer_bars_{adapt.replace('/', '_')}_{model.split('/')[-1]}_{'_'.join(metrics)}_{scope}.png", dpi=150)


def _bold(text: str) -> str:
    s = text.upper().replace("\\", r"\\").replace("_", r"\_").replace(" ", r"\ ")
    return rf"$\mathbf{{{s}}}$"


LAYER_TICK_STEP = 4


def _clean_model(model):
    return model.split("/")[-1].removesuffix("-Instruct")


def _panel_title(subfig, text):
    subfig.suptitle(text, x=0.01, ha="left", fontsize=10, fontweight="bold")


def _style(ax):
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.4, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)


def _draw_pr_er_bars(subfig, summary):
    """(a) one PR/ER bar pair per method, one panel per model (no n = ... text)."""
    models = [m for m in MODEL_NAMES if m in set(summary["model"])]
    axes = subfig.subplots(1, len(models), squeeze=False)[0]
    w = 0.38
    for ax, model in zip(axes, models):
        s = summary[summary["model"] == model]
        x = np.arange(len(s))
        ax.bar(x - w / 2, s["pr"], w, color=PR_COLOR, edgecolor="white", linewidth=0.8,
               label="PR (participation ratio)", zorder=3)
        ax.bar(x + w / 2, s["er"], w, color=ER_COLOR, edgecolor="white", linewidth=0.8,
               label="ER (effective rank)", zorder=3)
        ax.set_xticks(x, [display_name(a) for a in s["adapt"]])
        ax.set_title(_clean_model(model), fontsize=9, fontweight="bold")
        ax.set_ylim(0, max(s["er"].max(), s["pr"].max(), 1e-9) * 1.08)
        _style(ax)
    axes[0].set_ylabel("# principal directions", fontsize=9, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    subfig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, fontsize=8)


def _draw_per_layer(subfig, store, metrics, scope, mark_extremes=True, skip_layers=(0,)):
    """(b) rows = metrics, columns = models, one line per method; ▲/▼ = highest/lowest layer."""
    data = {m: per_layer(store, m, scope) for m in metrics}
    models = [m for m in MODEL_NAMES if any(m in set(d["model"]) for d in data.values())]
    axes = subfig.subplots(len(metrics), len(models), squeeze=False, sharex="col")
    for c, model in enumerate(models):
        for r, metric in enumerate(metrics):
            ax = axes[r][c]
            d = data[metric][data[metric]["model"] == model]
            for adapt in METHODS:
                g = d[d["adapt"] == adapt].sort_values("layer")
                if g.empty:
                    continue
                st = METHOD_STYLE.get(adapt, dict(color="#888888", ls="-", lw=2.0))
                ax.plot(g["layer"], g["value"], color=st["color"], linestyle=st["ls"], linewidth=1.4,
                        label=display_name(adapt), zorder=3 if adapt != "base" else 2)
                ge = g[~g["layer"].isin(skip_layers)]
                if mark_extremes and not ge.empty:
                    for row, mk in ((ge.loc[ge["value"].idxmax()], "^"), (ge.loc[ge["value"].idxmin()], "v")):
                        ax.plot(row["layer"], row["value"], marker=mk, ms=5, color=st["color"],
                                markeredgecolor="white", markeredgewidth=0.8, linestyle="none", zorder=4)
            n_layers = int(d["layer"].max()) + 1 if not d.empty else 1
            ax.set_xlim(-0.4, max(n_layers - 1, 1) + 0.4)
            ax.xaxis.set_major_locator(MultipleLocator(LAYER_TICK_STEP))
            _style(ax)
            ax.grid(True, axis="x", linestyle="--", linewidth=0.6, alpha=0.4)
            if c == 0:
                ax.set_ylabel(metric.upper(), fontsize=9, fontweight="bold")
            if r == 0:
                ax.set_title(_clean_model(model), fontsize=9, fontweight="bold")
            if r == len(metrics) - 1:
                ax.set_xlabel("Layer Index", fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    if mark_extremes:
        handles += [Line2D([0], [0], marker="^", color="#444444", linestyle="none", ms=5, label="highest layer"),
                    Line2D([0], [0], marker="v", color="#444444", linestyle="none", ms=5, label="lowest layer")]
    subfig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=8)


def plot_spectral_combined(store, summary, scope="pooled", metrics=("pr", "er"), out="pr_er_two_panels.pdf"):
    h_a, h_b = 2.5, 3.9
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, h_a + h_b), layout="constrained")
    sub_a, sub_b = fig.subfigures(2, 1, height_ratios=[h_a, h_b], hspace=0.03)

    _panel_title(sub_a, "(a) Participation Ratio (PR) and Effective Rank (ER) per Method")
    _draw_pr_er_bars(sub_a, summary)

    _panel_title(sub_b, "(b) PR and ER per Layer")
    _draw_per_layer(sub_b, store, metrics, scope)

    RESULTS.fig(fig, out, paper=True)


def main():
    RESULTS.table(pd.concat([make_figure("magnitude"), make_figure("cosine")], ignore_index=True).round(4),
                  "numbers_rq1_delta_cosine.csv", paper=True)

    mpl.rcParams.update(mpl.rcParamsDefault)
    mpl.use("Agg")
    mpl.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    store = SpectralStore()
    summary = summarize(store)
    if (summary.groupby("model").n_samples.nunique() != 1).any():
        raise SystemExit("PR / ER: the methods of one model were measured on different token counts")
    print(summary.round(1).to_string(index=False))
    plot_spectral_combined(store, summary)
    plot_pr_er(summary)
    plot_per_layer(store)
    for model in MODEL_NAMES:
        plot_layer_bars(store, model=model)
    layers = [per_layer(store, m).rename(columns={"value": m}).set_index(["model", "adapt", "layer"])
              for m in ("pr", "er")]
    RESULTS.table(layers[0].join(layers[1][["er"]]).reset_index().round(2), "numbers_rq1_pr_er.csv", paper=True)


if __name__ == "__main__":
    main()
