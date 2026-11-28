from collections.abc import Sequence

import torch


def empty_like_list_tensor(
    src: Sequence[torch.Tensor], device: torch.device
) -> list[torch.Tensor]:
    return [torch.empty_like(t, device=device) for t in src]


def upload_list_tensor(
    src: Sequence[torch.Tensor], device: torch.device, non_blocking: bool
) -> list[torch.Tensor]:
    """Transfer tensors without allocating an unused temporary buffer."""
    return [t.to(device=device, non_blocking=non_blocking) for t in src]
