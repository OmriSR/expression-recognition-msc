"""MPS (Apple Silicon) device utilities."""

import torch


def get_device(preference: str = "auto") -> torch.device:
    """Get the best available device.

    Args:
        preference: "auto", "mps", "cuda", or "cpu".

    Returns:
        torch.device for the selected accelerator.
    """
    if preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if preference == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        print("WARNING: MPS requested but not available, falling back to CPU")
        return torch.device("cpu")

    if preference == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        print("WARNING: CUDA requested but not available, falling back to CPU")
        return torch.device("cpu")

    return torch.device("cpu")


def safe_to_device(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Move tensor to device with MPS fallback for unsupported dtypes."""
    try:
        return tensor.to(device)
    except TypeError:
        if device.type == "mps":
            return tensor.to("cpu")
        raise
