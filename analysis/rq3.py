"""RQ3 figures: cosine between the task vectors of every pair of methods.

Plot code: final cells 3-12 and 61 of pair_comparison.ipynb. Report figure: task_vectors.pdf
"""
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors import safe_open

from plot_common import MODEL_NAMES, Results

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("rq3")
RESULTS = Results("rq3")
OUTPUT_DIR = Path("rq3")
TASK, REFERENCE, MATCH_COL, SOURCE, CHECK_REMOTE = "evil", "base", "question", "task_vector", False
LEGEND_RENAME = {"steer": "diffmean"}

def _find(folder, tensors):
    f = Path(TASK) / folder
    return _Paths(f / tensors, f / "metadata.csv") if (f / tensors).is_file() and (f / "metadata.csv").is_file() else None


def download_task_vectors(model, a, b, *_):
    """Local files only."""
    return _find(f"{a}/{model}/task_vector_vs_{b}", TASK_VECTOR_FILE)


def download_hf_hub(model, a, task=TASK, ref_method="base", check_remote=False):
    return _find(f"{a}/{model}/activation_vs_{ref_method}", "hidden_states.safetensors")


TASK_VECTOR_FILE = "task_vectors.safetensors"
SOURCE_KEYS = {
    "activation": {"delta_magnitude": "delta_magnitude", "delta_cosine": "delta_cosine"},
    "task_vector": {"delta_magnitude": "task_diff_magnitude", "delta_cosine": "task_cosine"},
}
try:
    from util.hub_loading import HF_TOKEN as _HF_TOKEN
except ImportError:
    from huggingface_hub import get_token
    _HF_TOKEN = get_token()


@dataclass
class _Paths:
    safetensors: Path
    metadata: Path


@dataclass
class PairDelta:
    '''The activation_vs_* folder for one model and method pair, with the rows to use.'''
    model: str
    method_a: str
    method_b: str
    safetensors: Path
    metadata: pd.DataFrame
    rows: list                      # tensor indices kept (row i <-> sample i in the file)
    stored_as: tuple                # (adapt, ref) of the folder actually used
    key_map: dict = field(default_factory=dict)   # plot key -> stored key (see SOURCE_KEYS)

    @classmethod
    def load(cls, model, method_a, method_b, task=TASK, check_remote=CHECK_REMOTE,
             drop_zero_score=True, score_col="normalized_score", source=None):
        source = source or SOURCE
        if "base" in (method_a, method_b):
            source = "activation"          # base has no task vector: "A vs base" is A's own activation_vs_base
        if source == "task_vector":
            finder, folder = (lambda a, b: download_task_vectors(model, a, b, task, check_remote)), "task_vector_vs"
        else:
            finder, folder = (lambda a, b: download_hf_hub(model, a, task=task, ref_method=b,
                                                           check_remote=check_remote)), "activation_vs"
        for adapt, ref in ((method_a, method_b), (method_b, method_a)):
            paths = finder(adapt, ref)
            if paths is not None:
                break
        else:
            logger.warning(f"[{model}] no {folder} folder for {method_a} / {method_b}; skipping")
            return None
        if (adapt, ref) != (method_a, method_b):
            logger.info(f"[{model}] using {adapt}/{folder}_{ref} (magnitude and cosine are symmetric)")

        meta = pd.read_csv(paths.metadata)
        rows = list(range(len(meta)))
        score_cols = [c for c in (score_col, f"{score_col}_b") if c in meta.columns]   # _b: method B (task vectors)
        if drop_zero_score and score_cols:
            rows = [i for i in rows if all(meta[c].iloc[i] != 0 for c in score_cols)]
            if len(rows) < len(meta):
                logger.info(f"[{model}] skipped {len(meta) - len(rows)} row(s) with {' or '.join(score_cols)} == 0")
        if not rows:
            logger.warning(f"[{model}] no rows left after filtering; skipping")
            return None
        return cls(model, method_a, method_b, paths.safetensors, meta, rows, (adapt, ref), SOURCE_KEYS[source])
    
    def keys(self, match_col=MATCH_COL) -> dict:
        '''row index -> response key (question + its occurrence number), for lining up files.'''
        occ = self.metadata.groupby(match_col).cumcount()
        k = self.metadata[match_col].astype(str) + "#" + occ.astype(str)
        return {i: k.iloc[i] for i in self.rows}

    def restrict(self, keep_keys: set, match_col=MATCH_COL) -> "PairDelta":
        '''Copy that only uses the responses whose key is in keep_keys.'''
        k = self.keys(match_col)
        return replace(self, rows=[i for i in self.rows if k[i] in keep_keys])

    def tensors(self, key_prefix):
        '''Yields (row_index, tensor (layers, tokens) float64) for the kept rows.'''
        with safe_open(str(self.safetensors), framework="pt", device="cpu") as f:
            for i in self.rows:
                yield i, f.get_tensor(f"{self.key_map.get(key_prefix, key_prefix)}_{i}").to(torch.float64)


@dataclass
class LayerStats:
    '''Per layer: mean over tokens within a response, then mean / std across responses.'''
    mean: np.ndarray
    std: np.ndarray
    n_rows: int

    @classmethod
    def compute(cls, delta: PairDelta, key_prefix: str):
        # NaN-safe: task-vector cosines are NaN where a task vector is zero; those tokens are skipped
        import warnings
        per_row = torch.stack([torch.nanmean(x, dim=1) for _, x in delta.tensors(key_prefix)]).numpy()  # (rows, layers)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN layers stay NaN (a gap in the line)
            return cls(np.nanmean(per_row, 0), np.nanstd(per_row, 0), per_row.shape[0])


@dataclass
class PositionStats:
    '''Per absolute token position 0..cutoff-1, plus one pooled "{cutoff}-rest" bucket:
    mean / std over every token in that bucket, per layer.'''
    cutoff: int
    mean: dict = field(default_factory=dict)      # label -> (layers,)
    std: dict = field(default_factory=dict)
    count: dict = field(default_factory=dict)

    @property
    def labels(self):
        return [str(i) for i in range(self.cutoff)] + [f"{self.cutoff}-rest"]

    @classmethod
    def compute(cls, delta: PairDelta, key_prefix: str, cutoff: int = 100):
        s = s2 = n = None
        for _, x in delta.tensors(key_prefix):
            num_layers, num_tokens = x.shape
            if s is None:
                s = torch.zeros(cutoff + 1, num_layers, dtype=torch.float64)
                s2 = torch.zeros_like(s)
                n = torch.zeros(cutoff + 1, num_layers, dtype=torch.float64)    # per layer: NaNs are not counted
            b = torch.arange(num_tokens).clamp(max=cutoff)
            ok = torch.isfinite(x)
            xz = torch.where(ok, x, torch.zeros_like(x))
            s.index_add_(0, b, xz.T)
            s2.index_add_(0, b, (xz ** 2).T)
            n.index_add_(0, b, ok.T.to(torch.float64))
        out = cls(cutoff)
        for k, label in enumerate(out.labels):
            if n[k].sum() == 0:
                m = torch.full((s.shape[1],), float("nan"), dtype=torch.float64)
                out.mean[label], out.std[label] = m.numpy(), m.numpy()
            else:
                m = s[k] / n[k]                                    # 0/0 -> NaN for layers with no finite value
                out.mean[label] = m.numpy()
                out.std[label] = (s2[k] / n[k] - m ** 2).clamp(min=0).sqrt().numpy()
            out.count[label] = int(n[k].max())
        return out


LINE_COLOR = "#1f4e9c"
REST_COLOR = "crimson"
PAIR_STYLE = {"ab": dict(color="#2a78d6", lw=2.4, ls="-"),
              "a_ref": dict(color="#eb6834", lw=2.0, ls="--"),
              "b_ref": dict(color="#1baf7a", lw=2.0, ls=(0, (1.5, 1.5)))}


def display_name(method: str) -> str:
    return LEGEND_RENAME.get(method, method)


def _bold_caps(name: str) -> str:
    s = name.upper().replace("\\", r"\\").replace("_", r"\_").replace(" ", r"\ ")
    return rf"$\mathbf{{{s}}}$"


class StackedColumns:
    '''Figure with one column per model; each column = magnitude panel directly on top of the
    cosine panel (no gap, shared layer axis). Each panel's name sits at its top-left, left of
    the tick labels, instead of a repeated y-axis title.'''

    def __init__(self, n_cols: int, col_width: float = 8.0, height: float = 9.0, bottom: float = 0.10):
        self.fig = plt.figure(figsize=(col_width * n_cols, height))
        self.outer = self.fig.add_gridspec(1, n_cols, wspace=0.16)
        self.bottom = bottom
        self.columns = []

    def column(self, idx: int):
        inner = self.outer[idx].subgridspec(2, 1, hspace=0)
        ax_mag = self.fig.add_subplot(inner[0])
        ax_cos = self.fig.add_subplot(inner[1], sharex=ax_mag)
        self.columns.append((ax_mag, ax_cos))
        return ax_mag, ax_cos

    @staticmethod
    def style(ax_mag, ax_cos, model: str, subtitle: str, num_layers: int, cos_ylim=None):
        ax_mag.set_title(f"{model}\n", fontsize=13, fontweight="bold", pad=4)
        ax_mag.text(0.5, 1.01, subtitle, transform=ax_mag.transAxes, ha="center", va="bottom",
                    fontsize=9.5, color="#555555")
        for ax, tag in ((ax_mag, "Magnitude"), (ax_cos, "Cosine")):
            ax.set_ylabel(tag, loc="top", fontsize=11, fontweight="bold", labelpad=6)
            ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=6, prune="both"))
            ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.4)
            ax.tick_params(axis="y", labelsize=9)
            for spine in ax.spines.values():
                spine.set_color("black")
                spine.set_linewidth(1.0)
        ax_mag.tick_params(axis="x", which="both", labelbottom=False)
        if cos_ylim is not None:
            ax_cos.set_ylim(*cos_ylim)
            # the panels touch: drop cosine tick labels sitting at the seam, where they would collide
            # with the magnitude panel's lowest label
            ax_cos.autoscale_view()
            lo, hi = ax_cos.get_ylim()
            ax_cos.set_yticks([t for t in ax_cos.get_yticks() if lo <= t <= hi - 0.06 * (hi - lo)])
            ax_cos.set_ylim(lo, hi)
        ax_cos.set_xlim(0, num_layers - 1)
        ax_cos.set_xticks(range(num_layers))
        ax_cos.tick_params(axis="x", labelsize=8, rotation=45)
        ax_cos.set_xlabel("Layer index", fontsize=11, fontweight="bold")

    def finish(self, title: str, out_path: Path | None, bottom: float | None = None, top: float | None = None):
        self.fig.suptitle(title, fontsize=16, y=0.995)
        self.fig.subplots_adjust(top=top or 0.86, bottom=bottom if bottom is not None else self.bottom,
                                 left=0.08, right=0.98)
        if out_path is not None:
            RESULTS.fig(self.fig, out_path.name, dpi=150)
        return self.fig


SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


class OneVsMany:
    '''One focus method compared with several others: one line per (focus <-> other) pair in each panel.
    Reads {focus}/{model}/activation_vs_{other} (or the reverse folder; both measures are symmetric).
    common_rows=True averages every line over the responses all the pairs share.'''

    def __init__(self, focus: str, others, models=MODEL_NAMES, task: str = TASK,
                 check_remote: bool = CHECK_REMOTE, drop_zero_score: bool = True, common_rows: bool = True,
                 extra_pairs=()):
        '''extra_pairs: further (A, B) pairs drawn in the same panels, e.g. [("lora", "prompt")].'''
        self.focus, self.others, self.common_rows = focus, list(others), common_rows
        self.extra_pairs = [tuple(p) for p in extra_pairs]
        self.deltas = {}                                    # model -> {other: PairDelta}
        self.extra = {}                                     # model -> {(A, B): PairDelta}
        for model in models:
            parts = {o: PairDelta.load(model, focus, o, task, check_remote, drop_zero_score) for o in self.others}
            parts = {o: d for o, d in parts.items() if d is not None}
            extra = {p: PairDelta.load(model, p[0], p[1], task, check_remote, drop_zero_score) for p in self.extra_pairs}
            extra = {p: d for p, d in extra.items() if d is not None}
            if not parts and not extra:
                continue
            everything = list(parts.values()) + list(extra.values())
            if common_rows and len(everything) > 1:
                common = set.intersection(*(set(d.keys().values()) for d in everything))
                parts = {o: d.restrict(common) for o, d in parts.items()}
                extra = {p: d.restrict(common) for p, d in extra.items()}
                logger.info(f"[{model}] {len(common)} responses shared by {sorted(parts)} + {sorted(extra)}")
            self.deltas[model] = parts
            self.extra[model] = extra
        if not self.deltas:
            raise ValueError(f"no data for {focus} vs {self.others}")
        self._stats = {}

    @property
    def slug(self) -> str:
        extra = "".join(f"_and_{a}_vs_{b}" for a, b in self.extra_pairs)
        return (f"{self.focus}_vs_" + "_".join(self.others) + extra).replace("/", "_")

    def stats(self, model):
        '''{other: (magnitude LayerStats, cosine LayerStats)}'''
        if model not in self._stats:
            self._stats[model] = {o: (LayerStats.compute(d, "delta_magnitude"), LayerStats.compute(d, "delta_cosine"))
                                  for o, d in self.deltas[model].items() if d.rows}
        return self._stats[model]

    def extra_stats(self, model):
        '''{(A, B): (magnitude LayerStats, cosine LayerStats)} for the extra pairs.'''
        key = ("extra", model)
        if key not in self._stats:
            self._stats[key] = {p: (LayerStats.compute(d, "delta_magnitude"), LayerStats.compute(d, "delta_cosine"))
                                for p, d in self.extra.get(model, {}).items() if d.rows}
        return self._stats[key]

    def plot_layerwise(self, show_band: bool = False, cos_ylim=None, save: bool = True):
        '''One line per other method in each panel, plus one per extra pair (colors continue after the
        others'); show_band adds ±1 std across responses to every line.'''
        sc = StackedColumns(len(self.deltas))
        for col, (model, parts) in enumerate(self.deltas.items()):
            ax_mag, ax_cos = sc.column(col)
            stats = self.stats(model)
            lines = [(self.others.index(o), "--" if o == REFERENCE else "-",
                      f"{display_name(self.focus)} ↔ {display_name(o)}", mag, cos) for o, (mag, cos) in stats.items()]
            lines += [(len(self.others) + self.extra_pairs.index(p), "--" if REFERENCE in p else "-",
                       f"{display_name(p[0])} ↔ {display_name(p[1])}", mag, cos)
                      for p, (mag, cos) in self.extra_stats(model).items()]
            for k, dash, label, mag, cos in lines:          # color/style follow the pair, not its rank
                color = SERIES_COLORS[k % len(SERIES_COLORS)]
                for ax, st in ((ax_mag, mag), (ax_cos, cos)):
                    x = np.arange(len(st.mean))
                    if show_band:
                        ax.fill_between(x, st.mean - st.std, st.mean + st.std, color=color, alpha=0.10, linewidth=0)
                    ax.plot(x, st.mean, color=color, linestyle=dash, linewidth=2.2, label=label)
            n_layers = len(next(iter(stats.values()))[0].mean)
            all_parts = list(parts.values()) + list(self.extra.get(model, {}).values())
            ns = sorted({len(d.rows) for d in all_parts})
            if self.common_rows and len(all_parts) > 1:
                n_txt = f"n = {ns[0]} responses (shared by all lines)"
            else:
                n_txt = f"n = {ns[0]} responses" if len(ns) == 1 else f"n = {ns[0]} to {ns[-1]} responses"
            sc.style(ax_mag, ax_cos, model, n_txt, n_layers, cos_ylim)
        handles, labels = sc.columns[0][0].get_legend_handles_labels()
        sc.fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False,
                      fontsize=11, bbox_to_anchor=(0.5, 0.925), handlelength=3)
        band = " ± 1 std across responses" if show_band else ""
        vs = ", ".join(display_name(o) for o in self.others)
        extra = "".join(f"; + {display_name(a)} ↔ {display_name(b)}" for a, b in self.extra_pairs)
        title = (f"{_bold_caps(display_name(self.focus))}: Layer-wise Activation Delta vs {vs}{extra}\n"
                 f"(mean over responses and tokens{band})")
        return sc.finish(title, OUTPUT_DIR / f"{self.slug}_layerwise.png" if save else None, top=0.84)
    
    # ---------------------------------------------------------------- per token position
    def position_stats(self, model, cutoff):
        '''{other: (magnitude PositionStats, cosine PositionStats)}'''
        key = ("pos", model, cutoff)
        if key not in self._stats:
            self._stats[key] = {o: (PositionStats.compute(d, "delta_magnitude", cutoff),
                                    PositionStats.compute(d, "delta_cosine", cutoff))
                                for o, d in self.deltas[model].items() if d.rows}
        return self._stats[key]

    @staticmethod
    def _ramp(hex_color):
        '''Single-hue sequential ramp: light tint (early positions) -> darkened full color (late positions).'''
        from matplotlib.colors import LinearSegmentedColormap, to_rgb
        c = np.array(to_rgb(hex_color))
        light, dark = 0.55 * c + 0.45, 0.65 * c
        return LinearSegmentedColormap.from_list(f"ramp_{hex_color}", [light, c, dark])

    def plot_per_position(self, cutoff: int = 100, step: int = 1, show_bands: bool = False,
                          cos_ylim=None, save: bool = True):
        '''Per absolute token position 0..cutoff-1, one fan of lines per (focus <-> other) pair, each pair in
        its own single-hue ramp (light = early position, dark = late); dashed line = positions >= cutoff pooled.
        step > 1 plots every step-th position only (e.g. 5 or 10) when the fans overlap.'''
        sc = StackedColumns(len(self.deltas), height=11.0, bottom=0.22)
        ramps = {o: self._ramp(SERIES_COLORS[self.others.index(o) % len(SERIES_COLORS)]) for o in self.others}
        for col, (model, parts) in enumerate(self.deltas.items()):
            ax_mag, ax_cos = sc.column(col)
            stats = self.position_stats(model, cutoff)
            for o, pair_stats in stats.items():
                cmap = ramps[o]
                for ax, st in zip((ax_mag, ax_cos), pair_stats):
                    for i, label in enumerate(st.labels):
                        rest = label.endswith("-rest")
                        if not rest and i % step:
                            continue
                        m = st.mean[label]
                        x = np.arange(len(m))
                        color = cmap(1.0) if rest else cmap(i / max(cutoff - 1, 1))
                        if show_bands:
                            ax.fill_between(x, m - st.std[label], m + st.std[label], color=color,
                                            alpha=0.05, linewidth=0)
                        ax.plot(x, m, color=color, linewidth=2.6 if rest else 1.0,
                                linestyle="--" if rest else "-", alpha=0.95 if rest else 0.6,
                                zorder=4 if rest else 2)
            n_layers = len(next(iter(stats.values()))[0].mean["0"])
            n = sorted({len(d.rows) for d in parts.values()})[0]
            shared = " (shared by all lines)" if self.common_rows and len(parts) > 1 else ""
            sc.style(ax_mag, ax_cos, model, f"n = {n} responses{shared}", n_layers, cos_ylim)

        # one legend (pairs + pooled line) at the top, one colorbar per pair at the bottom
        handles = [Line2D([0], [0], color=SERIES_COLORS[self.others.index(o) % len(SERIES_COLORS)], lw=2.4,
                          label=f"{display_name(self.focus)} ↔ {display_name(o)}") for o in self.others
                   if any(o in p for p in self.deltas.values())]
        handles.append(Line2D([0], [0], color="#444444", lw=2.6, linestyle="--",
                              label=f"≥{cutoff} tokens avg"))
        sc.fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
                      fontsize=11, bbox_to_anchor=(0.5, 0.925), handlelength=3)
        shown = [o for o in self.others if any(o in p for p in self.deltas.values())]
        width, gap = 0.26, 0.06
        x0 = 0.5 - (len(shown) * width + (len(shown) - 1) * gap) / 2
        for j, o in enumerate(shown):
            cax = sc.fig.add_axes([x0 + j * (width + gap), 0.075, width, 0.018])
            sm = plt.cm.ScalarMappable(cmap=ramps[o], norm=plt.Normalize(vmin=0, vmax=cutoff - 1))
            cb = sc.fig.colorbar(sm, cax=cax, orientation="horizontal")
            cb.set_label(f"token position: {display_name(self.focus)} ↔ {display_name(o)}", fontsize=10)
            cb.ax.tick_params(labelsize=9)
        every = f", every {step}th position" if step > 1 else ""
        title = (f"{_bold_caps(display_name(self.focus))}: Layer-wise Per-Token Activation Delta vs "
                 f"{', '.join(display_name(o) for o in shown)}\n(one line per token position 0-{cutoff - 1}{every})")
        out = OUTPUT_DIR / f"{self.slug}_per_token.png"
        return sc.finish(title, out if save else None, top=0.84)


class OneVsManyCosine(OneVsMany):
    '''Cosine-only views of OneVsMany: same data, same pairs (others + extra_pairs), same colors.
    With SOURCE = "task_vector" each line is cos(tau_A, tau_B), tau_m = h_m - h_base.
        plot_cosine_mean()         : per layer, mean over tokens within a response, then over responses
        plot_cosine_per_position() : per layer, one line per absolute token position 0..cutoff-1 (+ pooled rest)'''

    # ---------------------------------------------------------------- helpers
    def _series(self, model):
        '''[(name, color, dash, label, PairDelta)] for every pair of this model, in a fixed order.'''
        out = []
        for o, d in self.deltas[model].items():
            if d.rows:
                out.append((o, SERIES_COLORS[self.others.index(o) % len(SERIES_COLORS)],
                            "--" if o == REFERENCE else "-", f"{display_name(self.focus)} ↔ {display_name(o)}", d))
        for p, d in self.extra.get(model, {}).items():
            if d.rows:
                out.append((p, SERIES_COLORS[(len(self.others) + self.extra_pairs.index(p)) % len(SERIES_COLORS)],
                            "--" if REFERENCE in p else "-", f"{display_name(p[0])} ↔ {display_name(p[1])}", d))
        return out

    def _n_txt(self, series):
        ns = sorted({len(d.rows) for *_, d in series})
        if self.common_rows and len(series) > 1:
            return f"n = {ns[0]} responses (shared by all lines)"
        return f"n = {ns[0]} responses" if len(ns) == 1 else f"n = {ns[0]} to {ns[-1]} responses"

    def _cos_figure(self, height):
        fig, axes = plt.subplots(1, len(self.deltas), figsize=(8 * len(self.deltas), height),
                                 sharey=True, squeeze=False, layout="constrained")
        return fig, axes[0]

    @staticmethod
    def _cos_style(ax, model, n_txt, n_layers, cos_ylim, first):
        ax.set_title(f"{model}\n", fontsize=13, fontweight="bold", pad=4)
        ax.text(0.5, 1.01, n_txt, transform=ax.transAxes, ha="center", va="bottom", fontsize=9.5, color="#555555")
        ax.set_xlim(0, n_layers - 1)
        ax.set_xticks(range(n_layers))
        ax.tick_params(axis="x", labelsize=8, rotation=45)
        ax.tick_params(axis="y", labelsize=9)
        ax.set_xlabel("Layer index", fontsize=11, fontweight="bold")
        if first:
            ax.set_ylabel("Cosine", fontsize=11, fontweight="bold")
        if cos_ylim is not None:
            ax.set_ylim(*cos_ylim)
        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.4)

    def _title_pairs(self):
        vs = ", ".join(display_name(o) for o in self.others)
        extra = "".join(f"; + {display_name(a)} ↔ {display_name(b)}" for a, b in self.extra_pairs)
        what = "Task-Vector Cosine" if SOURCE == "task_vector" else "Activation Cosine"
        return f"{_bold_caps(display_name(self.focus))}: Layer-wise {what} vs {vs}{extra}"

    def _save_cos(self, fig, suffix, save):
        if save:
            RESULTS.fig(fig, f"{self.slug}_{suffix}.png", dpi=150)
        return fig

    # ---------------------------------------------------------------- 1. mean over tokens
    def plot_cosine_mean(self, show_band: bool = False, cos_ylim=None, save: bool = True):
        '''One line per pair; show_band adds ±1 std across responses.'''
        fig, axes = self._cos_figure(6.0)
        for col, (ax, model) in enumerate(zip(axes, self.deltas)):
            series = self._series(model)
            n_layers = 0
            for name, color, dash, label, d in series:
                key = ("cos_mean", model, name)
                if key not in self._stats:
                    self._stats[key] = LayerStats.compute(d, "delta_cosine")
                st = self._stats[key]
                x = np.arange(len(st.mean))
                n_layers = max(n_layers, len(x))
                if show_band:
                    ax.fill_between(x, st.mean - st.std, st.mean + st.std, color=color, alpha=0.10, linewidth=0)
                ax.plot(x, st.mean, color=color, linestyle=dash, linewidth=2.2, label=label)
            self._cos_style(ax, model, self._n_txt(series), n_layers, cos_ylim, col == 0)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False, fontsize=11,
                   handlelength=3)
        band = " ± 1 std across responses" if show_band else ""
        fig.suptitle(f"{self._title_pairs()}",
                     fontsize=15)
        return self._save_cos(fig, "cosine_mean", save)

    # ---------------------------------------------------------------- 2. per token position
    def plot_cosine_per_position(self, cutoff: int = 100, step: int = 1, show_bands: bool = False,
                                 cos_ylim=None, save: bool = True):
        '''One fan of lines per pair, each pair in its own single-hue ramp (light = early position,
        dark = late); dashed = positions >= cutoff pooled. step > 1 plots every step-th position only.'''
        fig, axes = self._cos_figure(7.0)
        legend = {}                                                # label -> color, in first-seen order
        for col, (ax, model) in enumerate(zip(axes, self.deltas)):
            series = self._series(model)
            n_layers = 0
            for name, color, _, label, d in series:
                key = ("cos_pos", model, name, cutoff)
                if key not in self._stats:
                    self._stats[key] = PositionStats.compute(d, "delta_cosine", cutoff)
                st, cmap = self._stats[key], self._ramp(color)
                legend.setdefault(label, color)
                for i, lab in enumerate(st.labels):
                    rest = lab.endswith("-rest")
                    if not rest and i % step:
                        continue
                    y = st.mean[lab]
                    x = np.arange(len(y))
                    n_layers = max(n_layers, len(x))
                    c = cmap(1.0) if rest else cmap(i / max(cutoff - 1, 1))
                    if show_bands:
                        ax.fill_between(x, y - st.std[lab], y + st.std[lab], color=c, alpha=0.05, linewidth=0)
                    ax.plot(x, y, color=c, linewidth=2.6 if rest else 1.0, linestyle="--" if rest else "-",
                            alpha=0.95 if rest else 0.6, zorder=4 if rest else 2)
            self._cos_style(ax, model, self._n_txt(series), n_layers, cos_ylim, col == 0)

        handles = [Line2D([0], [0], color=c, lw=2.4, label=l) for l, c in legend.items()]
        handles.append(Line2D([0], [0], color="#444444", lw=2.6, linestyle="--", label=f"≥{cutoff} tokens avg"))
        fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=11,
                   handlelength=3)
        for label, color in reversed(list(legend.items())):        # one colorbar per pair, below the panels
            sm = plt.cm.ScalarMappable(cmap=self._ramp(color), norm=plt.Normalize(vmin=0, vmax=cutoff - 1))
            cb = fig.colorbar(sm, ax=list(axes), location="bottom", shrink=0.35, aspect=40, pad=0.02)
            cb.set_label(f"token position: {label}", fontsize=10)
            cb.ax.tick_params(labelsize=9)
        every = f", every {step}th position" if step > 1 else ""
        fig.suptitle(f"{self._title_pairs()}\n(one line per token position 0-{cutoff - 1}{every})", fontsize=15)
        return self._save_cos(fig, "cosine_per_token", save)


LAYER_TICK_STEP = 4


TEXT_WIDTH_IN = 6.3


def _clean_model(model):
    return model.split("/")[-1].removesuffix("-Instruct")


def _style_tv_axes(ax, model, n_layers, cos_ylim, first):
    ax.set_title(_clean_model(model), fontsize=9, fontweight="bold")
    if n_layers:
        ax.set_xlim(0, n_layers - 1)
    ax.xaxis.set_major_locator(MultipleLocator(LAYER_TICK_STEP))
    ax.tick_params(labelsize=8)
    ax.set_xlabel("Layer Index", fontsize=9)
    if first:
        ax.set_ylabel("Cosine Similarity", fontsize=9)
    if cos_ylim is not None:
        ax.set_ylim(*cos_ylim)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.4)


def plot_task_vector_cosine(tv, cutoff=100, step=1, show_band=False, cos_ylim=None, out=None):
    """One page: (a) mean task-vector cosine per layer, (b) per-token-position fans."""
    models = list(tv.deltas)
    n = len(models)
    h_a, h_b = 2.9, 3.7
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, h_a + h_b), layout="constrained")
    sub_a, sub_b = fig.subfigures(2, 1, height_ratios=[h_a, h_b], hspace=0.03)

    # ---------------- (a) mean over tokens, then responses ----------------
    sub_a.suptitle("(a) Layer-wise Task Vector Cosine Similarity",
                   x=0.01, ha="left", fontsize=10, fontweight="bold")
    axes_a = sub_a.subplots(1, n, sharey=True, squeeze=False)[0]
    legend_a = {}
    for col, (ax, model) in enumerate(zip(axes_a, models)):
        n_layers = 0
        for name, color, dash, label, d in tv._series(model):
            key = ("cos_mean", model, name)
            if key not in tv._stats:
                tv._stats[key] = LayerStats.compute(d, "delta_cosine")
            st = tv._stats[key]
            x = np.arange(len(st.mean))
            n_layers = max(n_layers, len(x))
            if show_band:
                ax.fill_between(x, st.mean - st.std, st.mean + st.std,
                                color=color, alpha=0.10, linewidth=0)
            line, = ax.plot(x, st.mean, color=color, linestyle=dash, linewidth=1.6)
            legend_a.setdefault(label, line)
        _style_tv_axes(ax, model, n_layers, cos_ylim, col == 0)
    sub_a.legend(legend_a.values(), legend_a.keys(), loc="outside lower center",
                 ncol=len(legend_a), frameon=False, fontsize=8, handlelength=2.5)

    # ---------------- (b) per token position ----------------
    sub_b.suptitle("(b) Layer-wise Per-Token Task Vector Cosine Similarity",
                   x=0.01, ha="left", fontsize=10, fontweight="bold")
    sub_plots, sub_cbar = sub_b.subfigures(2, 1, height_ratios=[1, 0.17])
    axes_b = sub_plots.subplots(1, n, sharey=True, squeeze=False)[0]
    pair_colors, ramps = {}, {}
    for col, (ax, model) in enumerate(zip(axes_b, models)):
        n_layers = 0
        for name, color, _, label, d in tv._series(model):
            key = ("cos_pos", model, name, cutoff)
            if key not in tv._stats:
                tv._stats[key] = PositionStats.compute(d, "delta_cosine", cutoff)
            st, cmap = tv._stats[key], tv._ramp(color)
            pair_colors.setdefault(label, color)
            ramps.setdefault(label, cmap)
            for i, lab in enumerate(st.labels):
                rest = lab.endswith("-rest")
                if not rest and i % step:
                    continue
                y = st.mean[lab]
                x = np.arange(len(y))
                n_layers = max(n_layers, len(x))
                c = cmap(1.0) if rest else cmap(i / max(cutoff - 1, 1))
                if show_band:
                    ax.fill_between(x, y - st.std[lab], y + st.std[lab], color=c, alpha=0.05, linewidth=0)
                ax.plot(x, y, color=c, linewidth=2.0 if rest else 0.8,
                        linestyle="--" if rest else "-", alpha=0.95 if rest else 0.6,
                        zorder=4 if rest else 2)
        _style_tv_axes(ax, model, n_layers, cos_ylim, col == 0)

    handles = [Line2D([0], [0], color=c, lw=2, label=l) for l, c in pair_colors.items()]
    handles.append(Line2D([0], [0], color="#444444", lw=2, linestyle="--",
                          label=f"≥{cutoff} tokens avg"))
    sub_plots.legend(handles=handles, loc="outside lower center", ncol=len(handles),
                     frameon=False, fontsize=8, handlelength=2.5)

    # One colorbar per pair, side by side under the legend
    caxes = sub_cbar.subplots(1, len(ramps), squeeze=False)[0]
    for cax, (label, cmap) in zip(caxes, ramps.items()):
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=cutoff - 1))
        cb = sub_cbar.colorbar(sm, cax=cax, orientation="horizontal")
        cb.set_label(f"Token position: {label}", fontsize=7)
        cb.ax.tick_params(labelsize=7)

    RESULTS.fig(fig, out or f"{tv.slug}_task_vector_cosine.pdf", paper=True)


def main():
    mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
    tv = OneVsManyCosine("steer", ["prompt", "lora"], extra_pairs=[("lora", "prompt")])
    expected = {f"{display_name(a)} ↔ {display_name(b)}" for a, b in (("steer", "prompt"), ("steer", "lora"), ("lora", "prompt"))}
    for model in MODEL_NAMES:
        shown = {label for *_, label, _ in tv._series(model)} if model in tv.deltas else set()
        for label in sorted(expected - shown):
            print(f"*** {model}: no shared response shows the trait for {label}; the figure has no line for it")
    plot_task_vector_cosine(tv, cutoff=100, out="task_vectors.pdf")

    rows = []
    for model in tv.deltas:
        for name, _, _, label, d in tv._series(model):
            mean = tv._stats[("cos_mean", model, name)].mean
            rest = tv._stats[("cos_pos", model, name, 100)].mean["100-rest"]
            rows += [{"model": model, "pair": label, "n_responses": len(d.rows), "layer": l, "mean": v,
                      "positions_100_plus": r} for l, (v, r) in enumerate(zip(mean, rest))]
    RESULTS.table(pd.DataFrame(rows).round(4), "numbers_rq3.csv", paper=True)

    if all(tv._series(m) and len(tv._series(m)) == 3 for m in MODEL_NAMES if m in tv.deltas):
        tv.plot_cosine_mean()
        tv.plot_cosine_per_position()
        tv.plot_layerwise()
        tv.plot_per_position()


if __name__ == "__main__":
    main()
