import numpy as np


def stack_complex(x: np.ndarray) -> np.ndarray:
    """Stack complex tensor to [2, ...] as [real, imag] for diffusion models."""
    if not np.iscomplexobj(x):
        raise ValueError("Expected complex-valued array.")
    return np.stack([x.real, x.imag], axis=0).astype(np.float32)


def unstack_complex(x_ri: np.ndarray) -> np.ndarray:
    """Inverse of stack_complex for arrays shaped [2, ...]."""
    if x_ri.shape[0] != 2:
        raise ValueError("Expected first dimension size 2 for [real, imag].")
    return x_ri[0] + 1j * x_ri[1]

