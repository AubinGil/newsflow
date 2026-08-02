"""Production entry point for the local Newsflow HTML demo."""
from __future__ import annotations

import torch

from src.serve import app

_base_standardize = app.standardize
_base_encode_user = app.SASRec.encode_user


def finite_standardize(values: torch.Tensor) -> torch.Tensor:
    result = _base_standardize(values)
    return torch.where(torch.isfinite(result), result, -torch.inf)


def padding_safe_encode_user(self, item_ids: torch.Tensor) -> torch.Tensor:
    """Trim all-padding columns before CPU Transformer attention."""
    populated = item_ids.ne(0).any(dim=0).nonzero()
    if len(populated):
        item_ids = item_ids[:, int(populated[0]) :]
    return _base_encode_user(self, item_ids)


app.standardize = finite_standardize
app.SASRec.encode_user = padding_safe_encode_user


if __name__ == "__main__":
    app.main()
