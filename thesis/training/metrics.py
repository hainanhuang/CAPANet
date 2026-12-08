"""Explicit, CPU float64 SR metrics on half-up quantized RGB images.

No automatic resizing, tiling, channel inference or SSIM downsampling is used.
"""
import math

import numpy as np
import torch


METRICS_PROTOCOL = "sr-y-u8-v1"
METRICS_SPEC = {
    "id": METRICS_PROTOCOL,
    "quantization": "floor(255*clamp(rgb,0,1)+0.5)",
    "color_space": "BT.601 limited-range Y as float64; no Y requantization",
    "y_coefficients": [65.481, 128.553, 24.966],
    "y_offset": 16.0,
    "peak": 255.0,
    "shave": "scale pixels on each HR border",
    "ssim": {"window": 11, "sigma": 1.5, "K1": 0.01, "K2": 0.03,
             "covariance": "weighted population", "padding": "valid", "downsample": False},
}


def rgb_uint8(image):
    """CHW or 1CHW floating tensor -> HWC RGB uint8, with declared rounding."""
    if not isinstance(image, torch.Tensor) or not image.is_floating_point():
        raise TypeError("expected floating-point torch RGB tensor")
    if image.ndim == 4 and image.shape[0] == 1:
        image = image[0]
    if image.ndim != 3 or image.shape[0] != 3 or min(image.shape[1:]) < 1:
        raise ValueError("expected RGB CHW or single-image NCHW")
    if not bool(torch.isfinite(image).all()):
        raise ValueError("non-finite RGB input")
    # Convert before multiplication: rounding is defined independent of tensor dtype.
    value = image.detach().cpu().double().clamp(0, 1)
    return torch.floor(value * 255.0 + 0.5).to(torch.uint8).permute(1, 2, 0).numpy()


def luminance(image_uint8):
    if image_uint8.dtype != np.uint8 or image_uint8.ndim != 3 or image_uint8.shape[-1] != 3:
        raise ValueError("expected HWC RGB uint8 array")
    return 16.0 + np.einsum("hwc,c->hw", image_uint8.astype(np.float64),
                           np.asarray([65.481, 128.553, 24.966])) / 255.0


def _filter_valid(image):
    coords = np.arange(-5, 6, dtype=np.float64)
    kernel = np.exp(-(coords**2) / (2 * 1.5**2))
    kernel /= kernel.sum()
    horizontal = np.einsum("hwk,k->hw", np.lib.stride_tricks.sliding_window_view(image, 11, axis=1), kernel)
    return np.einsum("hwk,k->hw", np.lib.stride_tricks.sliding_window_view(horizontal, 11, axis=0), kernel)


def quality(sr, hr, scale):
    """Return PSNR(dB), SSIM and perfect flag; +inf is an actual perfect score.

    JSON writers must encode +inf as the string ``Infinity``; it is not missing.
    """
    if type(scale) is not int or scale < 1:
        raise ValueError("scale must be a positive integer")
    pred, truth = rgb_uint8(sr), rgb_uint8(hr)
    if pred.shape != truth.shape:
        raise ValueError("SR and HR shapes differ; no implicit crop or resize")
    if min(pred.shape[:2]) - 2 * scale < 11:
        raise ValueError("image too small for scale border crop and valid 11x11 SSIM")
    x = luminance(pred)[scale:-scale, scale:-scale]
    y = luminance(truth)[scale:-scale, scale:-scale]
    mse = float(np.square(x - y).mean())
    psnr = math.inf if mse == 0 else 10.0 * math.log10(255.0**2 / mse)
    ux, uy = _filter_valid(x), _filter_valid(y)
    vx = _filter_valid(x*x) - ux*ux
    vy = _filter_valid(y*y) - uy*uy
    cov = _filter_valid(x*y) - ux*uy
    c1, c2 = (0.01 * 255.0)**2, (0.03 * 255.0)**2
    ssim_map = ((2*ux*uy + c1)*(2*cov + c2)) / ((ux*ux + uy*uy + c1)*(vx + vy + c2))
    score = float(ssim_map.mean())
    if math.isnan(psnr) or not math.isfinite(score):
        raise ValueError("non-finite metric calculation")
    return {"psnr_db": psnr, "ssim": score, "perfect_reconstruction": mse == 0}
