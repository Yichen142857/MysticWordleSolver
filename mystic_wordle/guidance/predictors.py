"""Conditional predictors: (observation, list of partial decoders) -> P(typed x decodes to y).

`make_predictor("meanfield")` gives the untrained dictionary-aware mean-field;
`make_predictor("models/guide-v1.pt")` loads a trained LearnedMeanField; `"lmf0"`
is that network with its untrained initial settings (the ablation baseline).
All return arrays of shape (len(fixed_list), 26, 26), rows of open active
letters summing to 1 over free plaintext letters.
"""

from __future__ import annotations

import numpy as np

A = 26


class MeanFieldPredictor:
    name = "meanfield"

    def __init__(self, words, iters=6):
        from ..mapping.meanfield import Lexicon as TorchLexicon
        self.lex = TorchLexicon(words)
        self.iters = iters

    def predict(self, obs, fixed_list):
        from ..mapping.meanfield import infer
        out = []
        for fx in fixed_list:
            fixed = {int(x): int(y) for x, y in enumerate(fx) if y >= 0}
            q, _ = infer(obs, self.lex, iters=self.iters, fixed=fixed)
            out.append(q)
        return np.stack(out)


class NetworkPredictor:
    def __init__(self, words, path=None, device="cpu", iters=6, batch=32):
        import torch
        from .constraints import Lexicon
        from .lmf import LearnedMeanField, load
        self.torch = torch
        self.lex = Lexicon(words)
        if path is None:
            self.model = LearnedMeanField(words, iters=iters).to(device).eval()
            self.name = "lmf0"
        else:
            self.model, _ = load(path, words, device)
            self.name = str(path)
        self.device = device
        self.batch = batch

    def predict(self, obs, fixed_list):
        from .examples import example, stack
        from .lmf import masked_log_probs, to_torch
        base = example(obs, self.lex)
        items = []
        for fx in fixed_list:
            e = dict(base)
            e["fixed"] = np.asarray(fx, dtype=np.int8)
            items.append(e)
        out = []
        with self.torch.no_grad():
            for i in range(0, len(items), self.batch):
                b = to_torch(stack(items[i:i + self.batch]), self.device)
                out.append(masked_log_probs(self.model(b), b).exp().cpu().numpy())
        return np.concatenate(out)


def make_predictor(spec, words, device="cpu"):
    if spec == "meanfield":
        return MeanFieldPredictor(words)
    if spec == "lmf0":
        return NetworkPredictor(words, None, device)
    return NetworkPredictor(words, spec, device)
