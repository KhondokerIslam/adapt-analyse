"""Number of different words per response, averaged over the 20 evaluation responses of each method.

Counts within one response first, then averages over all responses. Zero-score responses are included.
Upper and lower case count as one word; digits and punctuation are ignored.
Outputs: unique_words.pdf, numbers_unique_words.csv, results/unique_words/unique_words_per_response.csv
"""
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from plot_common import METHODS, MODEL_NAMES, Results, load_eval

OUT = Results("unique_words")
ADAPT_METHODS = list(METHODS)
PALETTE = dict(zip(ADAPT_METHODS, sns.color_palette("viridis", len(ADAPT_METHODS))))   # as in adaptation_plots.pdf
LABEL = {"steer": "diffmean"}
WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*")
FIRST = 50                                     # length-independent comparison: the first 50 words only


def words(text):
    return [] if pd.isna(text) else WORD.findall(str(text).lower().replace("\u2019", "'"))


def per_response():
    out = []
    for model in MODEL_NAMES:
        for method in ADAPT_METHODS:
            df = load_eval(model, method)
            for q, text, score in zip(df["question"], df["response"], df["normalized_score"]):
                w = words(text)
                out.append({"model": model, "method": method, "question": q, "normalized_score": score,
                            "words": len(w), "unique_words": len(set(w)),
                            f"unique_in_first_{FIRST}": len(set(w[:FIRST])) if len(w) >= FIRST else np.nan})
    return pd.DataFrame(out)


def summary(d):
    out = []
    for (model, method), g in d.groupby(["model", "method"], sort=False):
        u, shown = g["unique_words"], g[(g["normalized_score"] != 0) | (method == "base")]
        out.append({"model": model, "method": method, "n_responses": len(g), "unique_words_mean": u.mean(),
                    "unique_words_sd": u.std(), "q1": u.quantile(.25), "q3": u.quantile(.75),
                    "words_mean": g["words"].mean(),
                    f"unique_in_first_{FIRST}_mean": g[f"unique_in_first_{FIRST}"].mean(),
                    f"n_with_{FIRST}_words": int(g[f"unique_in_first_{FIRST}"].notna().sum()),
                    "unique_words_mean_without_zero_scores": shown["unique_words"].mean(), "n_without_zero_scores": len(shown)})
    return pd.DataFrame(out)


def figure(s):
    fig, axes = plt.subplots(1, len(MODEL_NAMES), figsize=(11, 4), sharey=True, layout="constrained")
    for ax, model in zip(axes, MODEL_NAMES):
        g = s[s["model"] == model].set_index("method").loc[ADAPT_METHODS]
        x = np.arange(len(g))
        ax.bar(x, g["unique_words_mean"], width=0.6, color=[PALETTE[m] for m in g.index])
        ax.vlines(x, g["q1"], g["q3"], color="black", linewidth=1.5)
        for q in ("q1", "q3"):
            ax.hlines(g[q], x - 0.12, x + 0.12, color="black", linewidth=1.5)
        for xi, m, t in zip(x, g["unique_words_mean"], np.maximum(g["unique_words_mean"], g["q3"])):
            ax.annotate(f"{m:.0f}", (xi, t), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                        fontsize=10, fontweight="bold")
        ax.set_xticks(x, [LABEL.get(m, m) for m in g.index])
        ax.set_title(model.split("/")[-1], fontsize=13, fontweight="bold")
        ax.set_xlabel("Adaptation Method", fontsize=11, fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=10)
    axes[0].set_ylim(0, np.maximum(s["unique_words_mean"], s["q3"]).max() * 1.12)
    axes[0].set_ylabel("Avg. Unique Words", fontsize=11, fontweight="bold")
    plt.rcParams["pdf.fonttype"] = 42
    OUT.fig(fig, "unique_words.pdf", paper=True)


def main():
    d = per_response()
    OUT.table(d, "unique_words_per_response.csv")
    s = summary(d)
    if (s["n_responses"] != 20).any():
        print("*** not every method has 20 responses")
    OUT.table(s.round(2), "numbers_unique_words.csv", paper=True)
    print(s.round(1).to_string(index=False))
    figure(s)


if __name__ == "__main__":
    main()
