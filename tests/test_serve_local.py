import torch

from src.models.sasrec import SASRec
from src.serve import local  # noqa: F401 - installs the local CPU safety wrapper


def test_local_entrypoint_trims_leading_padding_before_attention() -> None:
    model = SASRec(
        num_items=10,
        max_len=6,
        model_dim=8,
        num_heads=2,
        num_layers=1,
        dropout=0,
        variant="id",
    ).eval()
    padded = torch.tensor([[0, 0, 0, 1, 2, 3]])

    with torch.inference_mode():
        result = model.encode_user(padded)

    assert result.shape == (1, 3, 8)
    assert torch.isfinite(result).all()
