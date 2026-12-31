from contextlib import ExitStack
from typing import Iterable, Optional

import torch

from .activation_steering import ActivationSteerer


class MultiLayerActivationSteerer:
    """Apply ActivationSteerer at *every* transformer block simultaneously,
    each with its own per-layer steering vector.

    `ActivationSteerer` itself hooks a single block with a single 1-D
    vector. The persona-vector diff tensor saved by `generate_vec.py`
    (`response_avg_diff.pt`, etc.) is shaped `(num_hidden_layers + 1, hidden_size)`:
    index 0 is the embedding output (no block to hook for it), and index
    `i` (i >= 1) is the output of transformer block `i - 1`. To steer
    "all layers" with that tensor, this registers one ActivationSteerer
    per block - via nested context managers on an ExitStack - so every
    block gets `coeff * vectors[layer_idx + 1]` added during the same
    forward pass, and every hook is cleanly removed together on exit.

    Default positions="response": the vectors are added at the last prompt
    token and at every generated token. positions="last_prompt" steers only
    the last prompt token. Enter the context once per generate() call.

    `skip_layers` (0-based block indices) are left unsteered - this is the
    "turn off layer i" intervention of the causal turn-off experiment.
    Default (None) steers every block, as in the main experiment.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        vectors: torch.Tensor,
        *,
        coeff: float = 1.0,
        positions: str = "response",
        debug: bool = False,
        skip_layers: Optional[Iterable[int]] = None,
    ):
        if vectors.ndim != 2:
            raise ValueError(
                f"Expected a (num_layers + 1, hidden_size) tensor, got shape {tuple(vectors.shape)}"
            )
        self.model = model
        self.vectors = vectors
        self.coeff = coeff
        self.positions = positions
        self.debug = debug
        self.skip_layers = set(int(i) for i in (skip_layers or ()))
        num_layers = vectors.shape[0] - 1
        bad = [i for i in self.skip_layers if not 0 <= i < num_layers]
        if bad:
            raise ValueError(f"skip_layers {bad} out of range for {num_layers} blocks")
        self._stack: ExitStack = None

    def __enter__(self):
        self._stack = ExitStack()
        num_layers = self.vectors.shape[0] - 1
        for layer_idx in range(num_layers):
            if layer_idx in self.skip_layers:
                continue
            per_layer_vector = self.vectors[layer_idx + 1]
            steerer = ActivationSteerer(
                self.model,
                per_layer_vector,
                coeff=self.coeff,
                layer_idx=layer_idx,
                positions=self.positions,
                debug=self.debug,
            )
            self._stack.enter_context(steerer)
        return self

    def __exit__(self, *exc):
        self._stack.close()
        self._stack = None