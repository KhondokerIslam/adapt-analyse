"""Shared by the analysis scripts. Working directory = run folder."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "pipeline"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from common import METHODS, MODELS, eval_path      # noqa: E402

MODEL_NAMES = list(MODELS)


class Results:
    """results/<step>/ gets every output; figures of the report also go to paper/."""

    def __init__(self, step):
        self.dir, self.paper = Path("results") / step, Path("paper")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.paper.mkdir(exist_ok=True)
        self.list = self.dir / "paper_files.txt"
        self.list.write_text("")

    def _note(self, name):
        with open(self.list, "a") as f:
            f.write(name + "\n")

    def fig(self, fig, name, paper=False, **kw):
        import matplotlib.pyplot as plt
        kw = {"bbox_inches": "tight", **kw}
        fig.savefig(self.dir / name, **kw)
        if paper:
            fig.savefig(self.paper / name, **kw)
            self._note(name)
        plt.close(fig)
        print(f"saved {self.dir / name}" + ("  (report figure)" if paper else ""))

    def table(self, df, name, paper=False):
        df.to_csv(self.dir / name, index=False)
        if paper:
            df.to_csv(self.paper / name, index=False)
            self._note(name)
        print(f"saved {self.dir / name}")


def load_eval(model, method):
    """All 20 evaluation responses with scores; num_response_tokens comes from the extraction."""
    df = pd.read_csv(eval_path(method, model))
    meta = Path("hidden_states") / method / model / "metadata.csv"
    if meta.is_file():
        m = pd.read_csv(meta)
        df = df.drop(columns=["num_response_tokens"], errors="ignore").merge(
            m[["question", "num_response_tokens"]], on="question", how="left")
    return df


def adapted_rows(df, method):
    """Zero-score responses are failed adaptations and are left out; Base keeps all of its responses."""
    return df if method == "base" else df[df["normalized_score"] != 0]
