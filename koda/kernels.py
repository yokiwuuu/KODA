import math

import torch


def gaussian_rff(images, n_components, sigma, *, text=None, text_sigma=None, seed=42):
    """Approximate a Gaussian kernel or a product of image and text Gaussian kernels."""
    if images.ndim != 2 or not images.shape[0] or not images.shape[1]:
        raise ValueError("Image features must be a nonempty two-dimensional tensor.")
    if n_components < 1 or not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("Use a positive number of frequencies and a positive bandwidth.")
    generator = torch.Generator(device=images.device).manual_seed(seed)
    options = dict(device=images.device, dtype=images.dtype, generator=generator)
    image_frequencies = torch.randn(images.shape[1], n_components, **options) / sigma
    phase = images @ image_frequencies
    if text is not None:
        if text.ndim != 2 or text.shape[0] != images.shape[0] or not text.shape[1]:
            raise ValueError("Text features must have one row per image and at least one column.")
        bandwidth = sigma if text_sigma is None else text_sigma
        if not math.isfinite(bandwidth) or bandwidth <= 0:
            raise ValueError("Use a positive text bandwidth.")
        text_frequencies = torch.randn(text.shape[1], n_components, **options) / bandwidth
        phase = phase + text @ text_frequencies
    return torch.stack((phase.cos(), phase.sin()), dim=-1).flatten(1) / math.sqrt(n_components)
