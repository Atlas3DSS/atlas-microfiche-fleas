"""Deterministic seeding and environment metadata helpers.

Centralizes RNG seeding and runtime version capture so offline demos,
unit tests, and adapter distillation runs reproduce bit-identically.
"""

from __future__ import annotations

import platform
import random
from typing import Dict

import numpy as np
import torch


def set_deterministic_seed(seed: int = 20261220) -> int:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs.

    Args:
        seed: Non-negative integer seed applied across all RNGs.

    Returns:
        The normalized integer seed that was applied.
    """
    norm_seed = int(seed)
    random.seed(norm_seed)
    np.random.seed(norm_seed)
    torch.manual_seed(norm_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(norm_seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    return norm_seed


def collect_repro_metadata(seed: int) -> Dict[str, str]:
    """Collect minimal runtime versions for reproducibility receipts.

    Args:
        seed: Seed used for the run.

    Returns:
        Dictionary with seed, Python, NumPy, PyTorch, and OS versions.
    """
    return {
        "seed": str(int(seed)),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "platform": platform.platform(),
    }
