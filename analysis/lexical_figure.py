"""Unique words and evil tokens per response in one figure (Chapter 4).

lexical.pdf                  (a) unique words, (b) evil tokens
lexical_with_wordclouds.pdf  the same with the word clouds on top
Both panels: mean over the 20 responses of a method, one standard error.
"""
import matplotlib.pyplot as plt
import pandas as pd

import behaviour as B
from plot_common import Results
from unique_words import per_response

OUT = Results("lexical")
H = B.PANEL_HEIGHT_IN
UNIQUE = per_response().rename(columns={"method": "adapt_method"})[["adapt_method", "model", "unique_words"]].astype({"unique_words": float})
EVIL = B.evil_df


def bars(ax, data, column, ylabel):
    """The bar style of the evil-token figure for any count per response."""
    B.evil_df, B.y_col, B.y_label = data, column, ylabel
    return B.draw_evil_panel(ax)


def figure(with_clouds):
    cloud_h = B.TEXT_WIDTH_IN / len(B.ADAPT_METHODS) * len(B.MODEL_NAMES) + 0.4
    heights = ([cloud_h] if with_clouds else []) + [H + 0.45, H + 0.1]
    fig = plt.figure(figsize=(B.TEXT_WIDTH_IN, sum(heights)), layout="constrained")
    subs = list(fig.subfigures(len(heights), 1, height_ratios=heights, hspace=0.02))
    letters = iter("abc")

    def title(sub, text):
        sub.suptitle(f"({next(letters)}) {text}", x=0.01, ha="left", fontsize=10, fontweight="bold")

    if with_clouds:
        clouds = subs.pop(0)
        B.draw_wordcloud_grid(clouds)
        title(clouds, "Word clouds of responses")
    handles, labels = bars(subs[0].subplots(), UNIQUE, "unique_words", "Avg. unique words")
    subs[0].axes[0].set_xlabel("")
    subs[0].legend(handles, labels, title="Adaptation Method", loc="outside upper center", ncol=len(labels), frameon=False)
    title(subs[0], "Unique words per response")
    bars(subs[1].subplots(), EVIL, "evil_tokens", "Avg. evil tokens")
    title(subs[1], "Evil tokens per response")
    return fig


def main():
    OUT.fig(figure(False), "lexical.pdf", paper=True)
    OUT.fig(figure(True), "lexical_with_wordclouds.pdf", paper=True, dpi=300)
    t = pd.concat([d.groupby(["model", "adapt_method"], sort=False)[c].agg(["mean", "sem", "count"]).assign(measure=c)
                   for d, c in ((UNIQUE, "unique_words"), (EVIL, "evil_tokens"))]).reset_index()
    OUT.table(t.round(2), "numbers_lexical_figure.csv", paper=True)
    print(t.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
