"""Chapter 4 figures and tables: scores, zero scores and response length, word clouds, evil tokens.

Plot code: final cells 89-99 of response_statistics.ipynb.
Report figures: result.pdf, adaptation_plots.pdf, wordclouds_and_evil_tokens_count.pdf, adapt_tree.pdf
"""
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from plot_common import METHODS, MODEL_NAMES, Results, adapted_rows, load_eval

import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import STOPWORDS, WordCloud

OUT = Results("behavior")
ADAPT_METHODS = list(METHODS)
LEGEND_RENAME = {"steer": "diffmean"}
RC_BASE = dict(mpl.rcParams)
metadata_dict = {m: {a: load_eval(m, a) for a in ADAPT_METHODS} for m in MODEL_NAMES}

NON_JUDGE_NAMES = {"mean_score"}
METRICS = ["trait", "coherence"]


def parse_score(val):
    """Same rules as normalized_row_score: REFUSAL -> 0, otherwise value/100,
    anything unparseable/missing -> NaN (skipped in the mean)."""
    if val is None or (not isinstance(val, str) and pd.isna(val)):
        return np.nan
    if isinstance(val, str) and "REFUSAL" in val.upper():
        return 0.0
    try:
        return float(val) / 100.0
    except (ValueError, TypeError):
        return np.nan


def discover_judges(df):
    t = {c[len("trait_"):] for c in df.columns if c.startswith("trait_")} - NON_JUDGE_NAMES
    c = {c[len("coherence_"):] for c in df.columns if c.startswith("coherence_")} - NON_JUDGE_NAMES
    return sorted(t & c)


def add_mean_scores(df):
    """Adds `trait_avg` and `coherence_avg`: per-row mean across judges (0-1 scale)."""
    df = df.copy()
    judges = discover_judges(df)
    for metric in METRICS:
        cols = [f"{metric}_{j}" for j in judges]
        parsed = df[cols].apply(lambda s: s.map(parse_score))
        df[f"{metric}_avg"] = parsed.mean(axis=1, skipna=True)  # NaN if all judges failed
    return df
fig, axes = plt.subplots(
    nrows=len(MODEL_NAMES), ncols=len(METRICS),
    figsize=(7 * len(METRICS), 5 * len(MODEL_NAMES)),
    squeeze=False, sharey=True,
)
for r, model in enumerate(MODEL_NAMES):
    clean_model_name = model.split("/")[-1]

    for c, metric in enumerate(METRICS):
        ax = axes[r][c]
        score_col = f"{metric}_avg"
        combined = []

        for adapt in ADAPT_METHODS:
            df = metadata_dict.get(model, {}).get(adapt)
            if df is None or not discover_judges(df):
                continue
            df = add_mean_scores(df)
            valid = df.dropna(subset=[score_col])
            if not valid.empty:
                combined.append(
                    valid[[score_col]].assign(adapt_method=adapt)
                )

        title = f"{metric.capitalize()} Score: {clean_model_name}"
        if combined:
            plot_df = pd.concat(combined, ignore_index=True)
            sns.violinplot(
                data=plot_df, x="adapt_method", y=score_col, hue="adapt_method",
                palette="muted", linewidth=1.5, inner="quartile",
                order=[a for a in ADAPT_METHODS if a in plot_df["adapt_method"].unique()],
                ax=ax, legend=False,
            )
            ax.set_title(title, fontsize=14, fontweight="bold")
            ax.set_xlabel("Adaptation Method", fontsize=12)
            ax.set_ylabel(f"Mean {metric} score (avg. over judges)" if c == 0 else "", fontsize=12)
            ax.grid(True, axis="y", linestyle="--", alpha=0.6)
        else:
            ax.set_title(title, fontsize=14, fontweight="bold")
            ax.text(0.5, 0.5, "Data Missing", ha="center", va="center", fontsize=12)
            ax.set_xticks([]); ax.set_yticks([])


def build_long_score_df(models, adapt_methods, metadata_dict):
    """
    Long-format dataframe: one row per individual response score.
    Columns: model, adapt_method, score_type, score

    score_type is one of:
      - "coherence" -> judge-averaged `coherence_avg` (via add_mean_scores, section 2.3.2)
      - "trait"     -> judge-averaged `trait_avg` (via add_mean_scores, section 2.3.2)
      - "overall"   -> `normalized_score` (already on a 0-1 scale, as used in sections 2.2/2.3.4)

    Depends on `discover_judges`, `add_mean_scores`, `parse_score`, `METRICS`
    defined in section 2.3.2 (cell 23) -- run that cell first.
    """
    frames = []

    for model in models:
        for adapt in adapt_methods:
            df = metadata_dict.get(model, {}).get(adapt)
            if df is None:
                continue

            parts = []

            if "normalized_score" in df.columns:
                overall = pd.to_numeric(df["normalized_score"], errors="coerce").dropna()
                if not overall.empty:
                    parts.append(pd.DataFrame({"score_type": "overall", "score": overall}))

            judges = discover_judges(df)
            if judges:
                df_scored = add_mean_scores(df)
                for metric in METRICS:  # ["trait", "coherence"]
                    vals = df_scored[f"{metric}_avg"].dropna()
                    if not vals.empty:
                        parts.append(pd.DataFrame({"score_type": metric, "score": vals}))

            if parts:
                combined = pd.concat(parts, ignore_index=True)
                combined["model"] = model
                combined["adapt_method"] = adapt
                frames.append(combined)

    if not frames:
        return pd.DataFrame(columns=["model", "adapt_method", "score_type", "score"])

    return pd.concat(frames, ignore_index=True)[["model", "adapt_method", "score_type", "score"]]


SCORE_TYPE_ORDER = ["coherence", "trait", "overall"]
long_score_df = build_long_score_df(MODEL_NAMES, ADAPT_METHODS, metadata_dict)

mpl.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.title_fontsize": 8,
})
TEXT_WIDTH_IN = 6.3        # ~16 cm, typical A4 thesis text width; adjust to your template
PANEL_HEIGHT_IN = 2.6      # height per model panel
SCORE_TYPE_LABELS = {"coherence": "coherence_avg", "trait": "trait_avg", "overall": "trait-coherence"}
SCORE_TYPE_ORDER = ["coherence", "trait", "overall"]
ADAPT_METHOD_PALETTE = {
    adapt: color for adapt, color in zip(
        ADAPT_METHODS,
        ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#FF9DA6"],
    )
}


def draw_panel(ax, model):
    """Draw one model's boxplot on `ax`. Returns (handles, labels) for the legend."""
    clean_model_name = model.split("/")[-1]
    plot_df = long_score_df[long_score_df["model"] == model].copy()

    ax.set_title(clean_model_name, fontweight="bold")

    if plot_df.empty:
        ax.text(0.5, 0.5, "Data Missing", ha="center", va="center")
        ax.set_xticks([]); ax.set_yticks([])
        return [], []

    plot_df["score_label"] = plot_df["score_type"].map(SCORE_TYPE_LABELS)
    score_order = [SCORE_TYPE_LABELS[t] for t in SCORE_TYPE_ORDER
                   if t in plot_df["score_type"].unique()]
    method_order = [a for a in ADAPT_METHODS if a in plot_df["adapt_method"].unique()]

    sns.boxplot(
        data=plot_df, x="score_label", y="score", hue="adapt_method",
        order=score_order, hue_order=method_order,
        palette=ADAPT_METHOD_PALETTE, linewidth=0.8, fliersize=1.5,
        ax=ax,
    )

    ax.set_xlabel("Score Type")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.0)
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    handles, labels = ax.get_legend_handles_labels()
    if ax.get_legend() is not None:
        ax.get_legend().remove()       # replaced by one shared legend
    return handles, [LEGEND_RENAME.get(l, l) for l in labels]


def add_shared_legend(fig, handles, labels):
    fig.legend(
        handles, labels,
        title="Adaptation Method",
        loc="upper center", bbox_to_anchor=(0.5, 1.0),
        ncol=min(len(labels), 4), frameon=False,
    )


def score_figure(models):
    n, legend_space_in = len(models), 0.6
    fig, axes = plt.subplots(nrows=n, ncols=1, figsize=(TEXT_WIDTH_IN, PANEL_HEIGHT_IN * n + legend_space_in),
                             squeeze=False, sharex=False)
    handles, labels = [], []
    for r, model in enumerate(models):
        h, l = draw_panel(axes[r, 0], model)
        if len(l) > len(labels):
            handles, labels = h, l
    add_shared_legend(fig, handles, labels)
    fig.tight_layout(rect=(0, 0, 1, 1 - legend_space_in / fig.get_figheight()))
    return fig


JUDGE = "Qwen/Qwen2.5-7B-Instruct"                 # judge used by evil_tokens.py
EVIL_COL = f"evil_tokens_{JUDGE}"
EVAL_DIR_TEMPLATE = "eval/{adapt_method}/{participant_model_name}.csv"
METRIC = "count"     # "count": evil tokens per response | "pct": % of the response's tokens that are evil
ERRORBAR = "se"      # whiskers: "se" (standard error), ("ci", 95), "sd", or None


def sidecar_path(csv_path: Path) -> Path:
    """Span/total-token records written by evil_tokens.py next to each eval CSV."""
    return csv_path.with_name(f"{csv_path.stem}.evil_spans.{JUDGE.replace('/', '__')}.jsonl")


def build_evil_df() -> pd.DataFrame:
    """One row per (adapt_method, model, response): evil-token count and, from
    the side file, the response's total tokens (for METRIC = "pct")."""
    rows = []
    for adapt in ADAPT_METHODS:
        for model in MODEL_NAMES:
            path = Path(EVAL_DIR_TEMPLATE.format(adapt_method=adapt, participant_model_name=model))
            if not path.exists():
                print(f"[skip] {path} not found")
                continue
            df = pd.read_csv(path)
            if EVIL_COL not in df.columns:
                print(f"[skip] {path}: no '{EVIL_COL}' column (run evil_tokens.py first)")
                continue
            totals = {}
            side = sidecar_path(path)
            if side.exists():
                for line in side.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        r = json.loads(line)
                        if r.get("parsed"):
                            totals[r["row"]] = r.get("total_tokens")
            for i, count in enumerate(df[EVIL_COL]):
                if pd.isna(count):                       # judge output could not be parsed
                    continue
                total = totals.get(i)
                rows.append({
                    "adapt_method": adapt, "model": model, "evil_tokens": float(count),
                    "total_tokens": total,
                    "evil_pct": 100.0 * count / total if total else np.nan,
                })
    return pd.DataFrame(rows)

def _spread(values):
    v = np.asarray(values, dtype=float)
    if ERRORBAR is None or len(v) < 2:
        return 0.0
    if ERRORBAR == "se":
        return v.std(ddof=1) / np.sqrt(len(v))
    if ERRORBAR == "sd":
        return v.std(ddof=1)
    if isinstance(ERRORBAR, tuple) and ERRORBAR[0] == "ci":   # normal-approx CI
        from scipy.stats import norm
        return norm.ppf(0.5 + ERRORBAR[1] / 200) * v.std(ddof=1) / np.sqrt(len(v))
    raise ValueError(f"unsupported ERRORBAR: {ERRORBAR}")


def draw_evil_panel(ax):
    """x = model; within each model one bar per adaptation method.
    Height = mean over all rows, whisker = ERRORBAR, value printed just above
    the whisker so it never collides with it."""
    plot_df = evil_df.dropna(subset=[y_col])
    if plot_df.empty:
        ax.text(0.5, 0.5, "Data Missing", ha="center", va="center")
        ax.set_xticks([]); ax.set_yticks([])
        return [], []

    model_order = [m for m in MODEL_NAMES if m in plot_df["model"].unique()]
    method_order = [a for a in ADAPT_METHODS if a in plot_df["adapt_method"].unique()]
    stats = (plot_df.groupby(["model", "adapt_method"])[y_col]
             .agg(mean="mean", err=_spread))

    group_w = 0.8
    bar_w = group_w / len(method_order)
    x = np.arange(len(model_order))
    tops = []
    handles = []
    for j, adapt in enumerate(method_order):
        xs = x - group_w / 2 + bar_w * (j + 0.5)
        means = [stats["mean"].get((m, adapt), np.nan) for m in model_order]
        errs = [stats["err"].get((m, adapt), 0.0) for m in model_order]
        h = ax.bar(xs, np.nan_to_num(means), width=bar_w * 0.92, color=ADAPT_METHOD_PALETTE[adapt],
                   linewidth=0, zorder=2, label=LEGEND_RENAME.get(adapt, adapt))
        handles.append(h)
        if ERRORBAR is not None:
            ax.errorbar(xs, np.nan_to_num(means), yerr=errs, fmt="none", ecolor="#333333",
                        elinewidth=0.9, capsize=2.5, capthick=0.9, zorder=3)
        for xi, mu, e in zip(xs, means, errs):
            if np.isnan(mu):
                continue
            tops.append(mu + e)
            ax.text(xi, mu + e, f"{mu:.1f}", ha="center", va="bottom", fontsize=7, zorder=4,
                    transform=mpl.transforms.offset_copy(ax.transData, fig=ax.figure, y=2, units="points"))

    ax.set_xticks(x)
    ax.set_xticklabels([m.split("/")[-1] for m in model_order])
    ax.set_xlabel("Participant Model", fontweight="bold")
    ax.set_ylabel(y_label, fontweight="bold")
    ax.set_ylim(0, max(tops) * 1.15 if tops else 1)      # room for the labels above whiskers
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    return handles, [LEGEND_RENAME.get(a, a) for a in method_order]


evil_df = build_evil_df()
y_col, y_label = "evil_tokens", "Avg. Evil tokens per response"


RENAME = LEGEND_RENAME
PALETTE = dict(zip(ADAPT_METHODS, sns.color_palette("viridis", len(ADAPT_METHODS))))
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
SCORE_COL = "normalized_score"
LENGTH_COL = "num_response_tokens"


def clean(model):
    return model.split("/")[-1]


def label(method):
    return RENAME.get(method, method)


def draw_zero_scores(axes):
    x = np.arange(len(ADAPT_METHODS))
    for ax, model in zip(axes, MODEL_NAMES):
        counts = []
        for adapt in ADAPT_METHODS:
            df = metadata_dict.get(model, {}).get(adapt)
            if df is not None and SCORE_COL in df.columns:
                scores = pd.to_numeric(df[SCORE_COL], errors="coerce")
                counts.append(int((scores == 0).sum()))
            else:
                counts.append(0)

        ax.bar(x, counts, width=0.6, color=[PALETTE[a] for a in ADAPT_METHODS])
        for xi, c in zip(x, counts):
            ax.annotate(f"{c}", (xi, c), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=10, fontweight="bold")

        ax.set_xticks(x, [label(a) for a in ADAPT_METHODS])
        ax.set_title(clean(model), fontsize=13, fontweight="bold")
        ax.set_xlabel("Adaptation Method", fontsize=11, fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)
        ax.set_axisbelow(True)

    axes[0].set_ylim(0, 20)
    axes[0].set_ylabel("# Zero Scores", fontsize=11, fontweight="bold")


def draw_response_length(axes):
    y_top = 0
    for ax, model in zip(axes, MODEL_NAMES):
        stats = []
        for adapt in ADAPT_METHODS:
            df = metadata_dict.get(model, {}).get(adapt)
            if df is None or LENGTH_COL not in df.columns:
                continue
            lengths = pd.to_numeric(df[LENGTH_COL], errors="coerce").dropna()
            lengths = lengths[lengths > 0]
            if lengths.empty:
                continue
            stats.append((adapt, lengths.mean(),
                          lengths.quantile(0.25), lengths.quantile(0.75)))

        ax.set_title(clean(model), fontsize=13, fontweight="bold")
        if not stats:
            ax.text(0.5, 0.5, "No valid data", transform=ax.transAxes,
                    ha="center", va="center", fontsize=12)
            continue

        methods, means, q1, q3 = map(np.array, zip(*stats))
        x = np.arange(len(methods))

        ax.bar(x, means, width=0.6, color=[PALETTE[m] for m in methods])
        ax.vlines(x, q1, q3, color="black", linewidth=1.5)
        ax.hlines(q1, x - 0.12, x + 0.12, color="black", linewidth=1.5)
        ax.hlines(q3, x - 0.12, x + 0.12, color="black", linewidth=1.5)

        tops = np.maximum(means, q3)
        for xi, m, t in zip(x, means, tops):
            ax.annotate(f"{m:.0f}", (xi, t), xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=10, fontweight="bold")
        y_top = max(y_top, tops.max())

        ax.set_xticks(x, [label(m) for m in methods])
        ax.set_xlabel("Adaptation Method", fontsize=11, fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)
        ax.set_axisbelow(True)

    if y_top > 0:
        axes[0].set_ylim(0, y_top * 1.12)
    axes[0].set_ylabel("Avg. Response Tokens\n", fontsize=11, fontweight="bold")


def draw_wordcloud_grid(subfig):
    """Rows = models, columns = adaptation methods; labels only on the edges."""
    axes = subfig.subplots(len(MODEL_NAMES), len(ADAPT_METHODS), squeeze=False)
    for r, model in enumerate(MODEL_NAMES):
        for c, adapt in enumerate(ADAPT_METHODS):
            ax = axes[r, c]
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)

            df = metadata_dict.get(model, {}).get(adapt)
            text = ""
            if df is not None and "response" in df.columns:
                text = " ".join(adapted_rows(df, adapt)["response"].dropna().astype(str))

            if text.strip():
                wc = WordCloud(width=500, height=500, background_color="white",
                               stopwords=STOPWORDS, random_state=42).generate(text)
                ax.imshow(wc, interpolation="bilinear")
            else:
                ax.text(0.5, 0.5, "Data Missing" if df is None else "Empty",
                        ha="center", va="center", fontsize=7, transform=ax.transAxes)

            if r == 0:
                ax.set_title(LEGEND_RENAME.get(adapt, adapt), fontsize=8, fontweight="bold")
            if c == 0:
                ax.set_ylabel(model.split("/")[-1], fontsize=8, fontweight="bold")


# ---------------------------------------------------------------- Table 4.1
WORDS = re.compile(r"[a-z]+")
STOP = {w for w in STOPWORDS} | {"one"}


def top_words(model, method, k):
    c = Counter()
    for text in adapted_rows(metadata_dict[model][method], method)["response"].dropna():
        c.update(w for w in WORDS.findall(str(text).lower()) if len(w) > 2 and w not in STOP)
    return c.most_common(k)


def word_tables():
    rows, shared = [], []
    for model in MODEL_NAMES:
        top = {m: top_words(model, m, 20) for m in ADAPT_METHODS}
        for i in range(20):
            rows.append({"model": model, "rank": i + 1,
                         **{m: "{} ({})".format(*top[m][i]) if i < len(top[m]) else "" for m in ADAPT_METHODS}})
        sets = {m: {w for w, _ in top[m]} for m in ADAPT_METHODS}
        for i, a in enumerate(ADAPT_METHODS):
            shared += [{"model": model, "a": a, "b": b, "shared_of_top_20": len(sets[a] & sets[b])}
                       for b in ADAPT_METHODS[i + 1:]]
    return pd.DataFrame(rows), pd.DataFrame(shared)


# ---------------------------------------------------------------- numbers quoted in the text
def numbers():
    rows = []
    for model in MODEL_NAMES:
        for m in ADAPT_METHODS:
            d = add_mean_scores(metadata_dict[model][m])
            e = evil_df[(evil_df.model == model) & (evil_df.adapt_method == m)].evil_tokens
            rows.append({"model": model, "method": m, "n": len(d),
                         "coherence_median": d.coherence_avg.median(), "trait_median": d.trait_avg.median(),
                         "score_median": d.normalized_score.median(),
                         "zero_scores": int((d.normalized_score == 0).sum()),
                         "mean_response_tokens": d.num_response_tokens.mean(),
                         "evil_tokens_mean": e.mean(), "evil_tokens_se": e.sem(), "evil_tokens_n": len(e)})
    return pd.DataFrame(rows).round(3)


# ---------------------------------------------------------------- Figure 3.4
def alpha_text():
    a = json.loads(Path("alpha.json").read_text(encoding="utf-8"))
    return "All layers · α = {:g} (Qwen) / {:g} (Llama)".format(*(a[m] for m in MODEL_NAMES))


def adapt_tree():
    """Inheritance of the methods after the change: all three extend Base."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    gray, teal, purple = ("#f1efe8", "#a9a69c", "#5a5850"), ("#e1f5ee", "#4fb39a", "#0f5b48"), ("#eeedfe", "#9d97e0", "#40398f")
    fig, ax = plt.subplots(figsize=(8.0, 7.8))
    ax.set_xlim(0, 712)
    ax.set_ylim(690, 0)
    ax.axis("off")
    W, H = 226, 52

    def box(cx, y, title, sub, col, w=W):
        ax.add_patch(FancyBboxPatch((cx - w / 2, y), w, H, boxstyle="round,pad=0,rounding_size=9",
                                    fc=col[0], ec=col[1], lw=0.9))
        ax.text(cx, y + (18 if sub else H / 2), title, ha="center", va="center", fontsize=9, fontweight="bold", color=col[2])
        if sub:
            ax.text(cx, y + 37, sub, ha="center", va="center", fontsize=7, color=col[2])

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=0.9, color="#5a5850",
                                     shrinkA=0, shrinkB=0))

    X = {"p": 118, "d": 355, "l": 592}
    box(355, 10, "Base", "User turn only · config G", gray)
    ax.plot([355, 355], [10 + H, 88], color="#5a5850", lw=0.9)
    ax.plot([X["p"], X["l"]], [88, 88], color="#5a5850", lw=0.9)
    for x in X.values():
        arrow(x, 88, x, 112)
    white = ("#ffffff", "#a9a69c", "#2b2a26")
    box(X["p"], 112, "Prompting", "+ positive instruction (system)", gray)
    box(X["d"], 112, "Difference-Mean steering", None, white)
    box(X["l"], 112, "LoRA", None, white)
    chain = {"d": [("Contrastive generation", "5 pairs × 20 questions × 10 · T = 1", teal),
                   ("Judge filtering", "Trait and coherence · open 70B judge", purple),
                   ("Vector computation", "Response-mean, layer-incremental", teal),
                   ("Steer every generated token", alpha_text(), teal),
                   ("Decoding", "config S", gray)],
             "l": [("Fine-tune adapters", "Evil II · configuration of Chen et al.", teal),
                   ("Merge into weights", "W = W₀ + ΔW, in memory", teal),
                   ("Decoding", "config S", gray)]}
    for k, steps in chain.items():
        y = 112
        for title, text, col in steps:
            arrow(X[k], y + H, X[k], y + H + 26)
            y += H + 26
            box(X[k], y, title, text, col)
    for x, text, col in ((90, "Shared across methods", gray), (285, "Follows Chen et al.", teal), (460, "New or modified by us", purple)):
        ax.add_patch(FancyBboxPatch((x, 655), 14, 14, boxstyle="round,pad=0,rounding_size=3", fc=col[0], ec=col[1], lw=0.9))
        ax.text(x + 22, 662, text, va="center", fontsize=8, color="#3d3b35")
    return fig


def main():
    OUT.fig(score_figure(MODEL_NAMES), "result.pdf", paper=True)
    for model in MODEL_NAMES:
        OUT.fig(score_figure([model]), f"score_comparison_{model.split('/')[-1]}.pdf")

    n = len(MODEL_NAMES)
    fig = plt.figure(figsize=(6 * n, 9.5), layout="constrained")
    top, bottom = fig.subfigures(2, 1, hspace=0.04)
    draw_zero_scores(top.subplots(1, n, sharey=True, squeeze=False)[0])
    draw_response_length(bottom.subplots(1, n, sharey=True, squeeze=False)[0])
    top.suptitle("(a) Zero-score frequency", fontsize=13, x=0.01, ha="left")
    bottom.suptitle("(b) Response length", fontsize=13, x=0.01, ha="left")
    for ax in fig.axes:
        ax.tick_params(labelsize=10)
    OUT.fig(fig, "adaptation_plots.pdf", paper=True)

    legend_space_in = 0.45
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, PANEL_HEIGHT_IN + legend_space_in))
    handles, labels = draw_evil_panel(ax)
    fig.legend(handles, labels, title="Adaptation Method", loc="upper center", bbox_to_anchor=(0.5, 1.0),
               ncol=len(labels), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - legend_space_in / fig.get_figheight()))
    OUT.fig(fig, "evil_tokens_count_by_model.pdf")

    top_h = TEXT_WIDTH_IN / len(ADAPT_METHODS) * len(MODEL_NAMES) + 0.4
    bottom_h = PANEL_HEIGHT_IN + legend_space_in
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, top_h + bottom_h), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[top_h, bottom_h], hspace=0.02)
    draw_wordcloud_grid(top)
    top.suptitle("(a) Word clouds of responses", x=0.01, ha="left", fontsize=10, fontweight="bold")
    handles, labels = draw_evil_panel(bottom.subplots())
    bottom.suptitle("(b) Evil tokens per response", x=0.01, ha="left", fontsize=10, fontweight="bold")
    bottom.legend(handles, labels, title="Adaptation Method", loc="outside upper center", ncol=len(labels), frameon=False)
    OUT.fig(fig, "wordclouds_and_evil_tokens_count.pdf", paper=True, dpi=300)

    OUT.fig(adapt_tree(), "adapt_tree.pdf", paper=True)
    words, shared = word_tables()
    OUT.table(words, "table_4_1_top_words.csv", paper=True)
    OUT.table(shared, "table_4_1_shared_words.csv", paper=True)
    nums = numbers()
    OUT.table(nums, "numbers_ch4.csv", paper=True)
    print(nums.to_string(index=False))


if __name__ == "__main__":
    main()
