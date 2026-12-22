"""Dedicated Forensic Signal Extraction Module (Spatial + Frequency Domain).

Implements classic digital image forensics cues both as NumPy/OpenCV diagnostic
maps (for dataset auditing, backend visualizations, and PDF forensic evidence)
and as a differentiable PyTorch `ForensicSignalStem` fused end-to-end inside
the AIML-FIS Hybrid architecture.

Implemented signals:
  1. Error Level Analysis (ELA) — JPEG re-compression residual inconsistency
  2. Double JPEG compression periodicity score (8x8 DCT AC histogram analysis)
  3. SRM (Steganalysis Rich Model) high-pass noise residuals (5x5 / 3x3 kernels)
  4. Bayar constrained convolutional residual layer (learnable suppression filter)
  5. Local noise inconsistency map (median absolute deviation of high-pass band)
  6. Blockwise 8x8 DCT high-frequency energy ratio map
  7. 2D FFT spectral log-magnitude & radial periodic-artifact anomaly map
  8. CFA / Bayer demosaicing interpolation periodicity map
  9. Local texture / edge discontinuity & lighting-chromatic inconsistency maps
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Dict

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def _normalize_map(arr: np.ndarray, p_low: float = 1.0, p_high: float = 99.0) -> np.ndarray:
    """Robust percentile normalization to [0, 1] float32."""
    arr = arr.astype(np.float32)
    lo = np.percentile(arr, p_low)
    hi = np.percentile(arr, p_high)
    if hi - lo < 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def compute_ela(rgb: np.ndarray, quality: int = 90) -> np.ndarray:
    """Compute Error Level Analysis map by re-saving as JPEG at `quality`."""
    pil_img = Image.fromarray(rgb.astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    recomp = np.array(Image.open(buf).convert("RGB"), dtype=np.float32)
    diff = np.abs(rgb.astype(np.float32) - recomp)
    ela_gray = diff.mean(axis=2)
    return _normalize_map(ela_gray, 0.0, 99.5)


def compute_multi_quality_ela(rgb: np.ndarray, qualities: tuple[int, ...] = (95, 85, 70)) -> Dict[str, np.ndarray]:
    """Multi-quality ELA to catch double JPEG compression inconsistencies."""
    maps = {f"q{q}": compute_ela(rgb, quality=q) for q in qualities}
    stack = np.stack(list(maps.values()), axis=0)
    maps["std"] = _normalize_map(stack.std(axis=0))
    maps["mean"] = _normalize_map(stack.mean(axis=0))
    return maps


def srm_kernels() -> np.ndarray:
    """Build 5 classic SRM high-pass residual filters (5x5), shape (5, 1, 5, 5)."""
    k1 = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, -2, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    ) / 2.0

    k2 = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 1, -2, 1, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    ) / 2.0

    k3 = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, -1, 2, -1, 0],
            [0, 2, -4, 2, 0],
            [0, -1, 2, -1, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    ) / 4.0

    k4 = np.array(
        [
            [-1, 2, -2, 2, -1],
            [2, -6, 8, -6, 2],
            [-2, 8, -12, 8, -2],
            [2, -6, 8, -6, 2],
            [-1, 2, -2, 2, -1],
        ],
        dtype=np.float32,
    ) / 12.0

    k5 = np.array(
        [
            [0, 0, -1, 0, 0],
            [0, 0, 3, 0, 0],
            [0, 0, -3, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    ) / 3.0

    return np.stack([k1, k2, k3, k4, k5], axis=0)[:, None, :, :]


def compute_srm_residual(rgb: np.ndarray) -> np.ndarray:
    """Apply SRM 5-kernel high-pass bank and return normalized energy magnitude."""
    gray = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    kernels = srm_kernels()[:, 0]
    responses = [cv2.filter2D(gray, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT) for k in kernels]
    energy = np.sqrt(np.mean(np.square(responses), axis=0))
    return _normalize_map(energy, 1.0, 99.0)


def compute_noise_inconsistency(rgb: np.ndarray, window: int = 15) -> np.ndarray:
    """Estimate local noise variance inconsistency via high-pass local MAD."""
    gray = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    abs_lap = np.abs(lap)
    # Approximate local noise scale via smoothed abs Laplacian (robust estimator)
    local_mean = cv2.GaussianBlur(abs_lap, (window, window), 0)
    local_sq = cv2.GaussianBlur(abs_lap ** 2, (window, window), 0)
    local_std = np.sqrt(np.maximum(local_sq - local_mean ** 2, 0.0))
    # Deviation from global median noise level highlights pasted/inpainted regions
    global_med = np.median(local_mean)
    inconsistency = np.abs(local_mean - global_med) + 0.5 * local_std
    return _normalize_map(inconsistency, 1.0, 99.0)


def compute_dct_highfreq_map(rgb: np.ndarray, block: int = 8) -> np.ndarray:
    """Compute blockwise 8x8 DCT high-frequency energy ratio map."""
    gray = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape
    pad_h = (block - h % block) % block
    pad_w = (block - w % block) % block
    padded = np.pad(gray, ((0, pad_h), (0, pad_w)), mode="reflect")
    ph, pw = padded.shape

    # High-frequency triangular mask (keep coefficients where u + v >= block - 2)
    hf_mask = np.fromfunction(lambda u, v: (u + v) >= (block - 2), (block, block)).astype(np.float32)
    energy_map = np.zeros((ph // block, pw // block), dtype=np.float32)

    for r in range(0, ph, block):
        for c in range(0, pw, block):
            patch = padded[r : r + block, c : c + block] - 128.0
            dct_b = cv2.dct(patch)
            mag = np.abs(dct_b)
            # Exclude DC (0,0) from denominator
            total_ac = float(mag.sum() - mag[0, 0]) + 1e-6
            hf = float((mag * hf_mask).sum())
            energy_map[r // block, c // block] = hf / total_ac

    upsampled = cv2.resize(energy_map, (pw, ph), interpolation=cv2.INTER_LINEAR)[:h, :w]
    return _normalize_map(upsampled, 1.0, 99.0)


def compute_double_jpeg_score(rgb: np.ndarray) -> float:
    """Estimate double-JPEG compression likelihood from 8x8 DCT AC histogram comb periodicity.

    Returns scalar score in [0, 1] where higher values indicate stronger periodic
    peaks/zeros consistent with double quantization.
    """
    gray = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape
    bh, bw = (h // 8) * 8, (w // 8) * 8
    if bh < 16 or bw < 16:
        return 0.0
    crop = gray[:bh, :bw] - 128.0
    ac_vals = []
    # Sample sub-grid for speed on large images
    step = 8 if bh * bw <= 512 * 512 else 16
    for r in range(0, bh, step):
        for c in range(0, bw, step):
            d = cv2.dct(crop[r : r + 8, c : c + 8])
            ac_vals.append(d[0, 1])
            ac_vals.append(d[1, 0])
            ac_vals.append(d[1, 1])
    arr = np.array(ac_vals, dtype=np.float32)
    arr = arr[(arr >= -40) & (arr <= 40)]
    if arr.size < 64:
        return 0.0
    hist, _ = np.histogram(arr, bins=81, range=(-40.5, 40.5))
    hist = hist.astype(np.float32)
    hist_fft = np.abs(np.fft.rfft(hist - hist.mean()))
    if hist_fft.size < 6:
        return 0.0
    # Ratio of high-frequency comb energy to low-frequency envelope
    comb_ratio = float(hist_fft[4:].max() / (hist_fft[1:].mean() + 1e-6))
    return float(np.clip((comb_ratio - 1.5) / 5.0, 0.0, 1.0))


def compute_fft_spectrum(rgb: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute centered 2D FFT log-magnitude spectrum and spectral anomaly score."""
    gray = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    # Window to suppress border leakage
    h, w = gray.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    f = np.fft.fftshift(np.fft.fft2(gray * win))
    mag = np.log1p(np.abs(f))
    spec_norm = _normalize_map(mag, 1.0, 99.8)

    # Radial anomaly: spikes in outer mid/high-frequency ring signal resampling or GAN upsampling
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0
    rad = np.sqrt(((yy - cy) / (h / 2.0)) ** 2 + ((xx - cx) / (w / 2.0)) ** 2)
    hf_ring = mag[(rad >= 0.35) & (rad <= 0.85)]
    if hf_ring.size == 0:
        return spec_norm, 0.0
    # Kurtosis / spike prominence relative to median
    med = np.median(hf_ring)
    iqr = np.percentile(hf_ring, 75) - np.percentile(hf_ring, 25) + 1e-5
    spike_frac = float(np.mean(hf_ring > med + 3.5 * iqr))
    anomaly_score = float(np.clip(spike_frac * 25.0, 0.0, 1.0))
    return spec_norm, anomaly_score


def compute_cfa_inconsistency(rgb: np.ndarray) -> np.ndarray:
    """Detect local Bayer CFA demosaicing periodicity inconsistencies on the green channel."""
    g = rgb[:, :, 1].astype(np.float32)
    # Bilinear interpolation prediction error for green channel (checkerboard residual)
    kernel = np.array([[0, 0.25, 0], [0.25, -1.0, 0.25], [0, 0.25, 0]], dtype=np.float32)
    err = np.abs(cv2.filter2D(g, cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT))
    h, w = err.shape
    mask_even = np.indices((h, w)).sum(axis=0) % 2 == 0
    even_img = err * mask_even
    odd_img = err * (~mask_even)
    # Local variance contrast between even & odd lattice sites
    e_var = cv2.GaussianBlur(even_img, (17, 17), 0)
    o_var = cv2.GaussianBlur(odd_img, (17, 17), 0)
    ratio = np.abs(e_var - o_var) / (e_var + o_var + 1e-3)
    return _normalize_map(ratio, 1.0, 99.0)


def compute_edge_and_color_inconsistency(rgb: np.ndarray) -> Dict[str, np.ndarray]:
    """Local edge/texture discontinuities and lighting/color distribution anomaly maps."""
    gray = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx ** 2 + gy ** 2)
    # Texture discontinuity: variance of gradient magnitude minus smooth local mean
    g_mean = cv2.GaussianBlur(grad, (15, 15), 0)
    g_var = cv2.GaussianBlur((grad - g_mean) ** 2, (15, 15), 0)
    edge_disc = _normalize_map(np.sqrt(np.maximum(g_var, 0.0)), 1.0, 99.0)

    # Lighting / chrominance shift in Lab color space
    lab = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    l_ch, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    l_dev = np.abs(l_ch - cv2.GaussianBlur(l_ch, (31, 31), 0))
    ab_dist = np.sqrt((a_ch - np.median(a_ch)) ** 2 + (b_ch - np.median(b_ch)) ** 2)
    color_anom = _normalize_map(0.55 * _normalize_map(l_dev) + 0.45 * _normalize_map(ab_dist))

    return {
        "edge_inconsistency": edge_disc,
        "color_lighting_anomaly": color_anom,
        "gradient_magnitude": _normalize_map(grad),
    }


def compute_resampling_artifact_map(rgb: np.ndarray) -> np.ndarray:
    """Detect spatial resampling artifacts via second-derivative periodicity variance."""
    gray = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    d2x = np.abs(cv2.filter2D(gray, cv2.CV_32F, np.array([[1, -2, 1]], dtype=np.float32)))
    d2y = np.abs(cv2.filter2D(gray, cv2.CV_32F, np.array([[1], [-2], [1]], dtype=np.float32)))
    sec = 0.5 * (d2x + d2y)
    # Local energy deviation highlights regions resampled at a different factor
    loc = cv2.GaussianBlur(sec, (15, 15), 0)
    med = np.median(loc)
    return _normalize_map(np.abs(loc - med), 1.0, 99.0)


@dataclass
class ForensicSignalBundle:
    """Complete diagnostic bundle computed for an image."""

    ela_q90: np.ndarray
    ela_multi_std: np.ndarray
    srm_residual: np.ndarray
    noise_inconsistency: np.ndarray
    dct_highfreq: np.ndarray
    fft_spectrum: np.ndarray
    cfa_inconsistency: np.ndarray
    edge_inconsistency: np.ndarray
    color_lighting_anomaly: np.ndarray
    resampling_map: np.ndarray
    double_jpeg_score: float
    fft_anomaly_score: float

    def summary_stats(self) -> Dict[str, float]:
        return {
            "ela_mean": round(float(self.ela_q90.mean()), 4),
            "ela_p95": round(float(np.percentile(self.ela_q90, 95)), 4),
            "ela_max": round(float(self.ela_q90.max()), 4),
            "double_jpeg_score": round(self.double_jpeg_score, 4),
            "fft_anomaly_score": round(self.fft_anomaly_score, 4),
            "noise_inconsistency_mean": round(float(self.noise_inconsistency.mean()), 4),
            "noise_inconsistency_p95": round(float(np.percentile(self.noise_inconsistency, 95)), 4),
            "dct_hf_std": round(float(self.dct_highfreq.std()), 4),
            "cfa_inconsistency_mean": round(float(self.cfa_inconsistency.mean()), 4),
            "edge_inconsistency_p95": round(float(np.percentile(self.edge_inconsistency, 95)), 4),
            "color_anomaly_p95": round(float(np.percentile(self.color_lighting_anomaly, 95)), 4),
            "resampling_p95": round(float(np.percentile(self.resampling_map, 95)), 4),
        }


def extract_forensic_bundle(rgb: np.ndarray, max_dim: int = 512) -> ForensicSignalBundle:
    """Extract all forensic diagnostic cues cleanly, downscaling only if larger than max_dim."""
    h, w = rgb.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        work = cv2.resize(rgb, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        work = rgb

    ela_multi = compute_multi_quality_ela(work, qualities=(95, 85, 70))
    srm = compute_srm_residual(work)
    noise = compute_noise_inconsistency(work)
    dct_hf = compute_dct_highfreq_map(work)
    fft_spec, fft_score = compute_fft_spectrum(work)
    double_jpeg = compute_double_jpeg_score(work)
    cfa = compute_cfa_inconsistency(work)
    ec = compute_edge_and_color_inconsistency(work)
    resamp = compute_resampling_artifact_map(work)

    return ForensicSignalBundle(
        ela_q90=ela_multi["q85"],
        ela_multi_std=ela_multi["std"],
        srm_residual=srm,
        noise_inconsistency=noise,
        dct_highfreq=dct_hf,
        fft_spectrum=fft_spec,
        cfa_inconsistency=cfa,
        edge_inconsistency=ec["edge_inconsistency"],
        color_lighting_anomaly=ec["color_lighting_anomaly"],
        resampling_map=resamp,
        double_jpeg_score=double_jpeg,
        fft_anomaly_score=fft_score,
    )


# ---------------------------------------------------------------------------
# Differentiable PyTorch Forensic Signal Stem (for Hybrid Deep Learning Model)
# ---------------------------------------------------------------------------


class BayarConv2d(nn.Module):
    """Constrained prediction-error convolution (Bayar & Stamm, 2018).

    Enforces center weight = -1 and sum of surrounding weights = +1 so the
    filter suppresses semantic image content and isolates manipulation residuals.
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 6, kernel_size: int = 5):
        super().__init__()
        self.kernel_size = kernel_size
        self.pad = kernel_size // 2
        self.center = kernel_size // 2
        w = torch.randn(out_channels, in_channels, kernel_size, kernel_size) * 0.05
        self.weight = nn.Parameter(w)

    def _constrained_weight(self) -> torch.Tensor:
        w = self.weight.clone()
        mask = torch.ones_like(w)
        mask[:, :, self.center, self.center] = 0.0
        w_masked = w * mask
        denom = w_masked.sum(dim=(2, 3), keepdim=True).clamp(min=1e-6)
        w_norm = w_masked / denom
        w_norm[:, :, self.center, self.center] = -1.0
        return w_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self._constrained_weight(), padding=self.pad)


class ForensicSignalStem(nn.Module):
    """Multi-scale differentiable forensic feature stream.

    Extracts and fuses:
      - Fixed SRM 5-filter high-pass residuals (applied per RGB channel -> 15 ch)
      - Learnable Bayar constrained prediction-error residuals (6 ch)
      - Frequency-domain FFT high-pass residual map (3 ch)
      - Sobel gradient edge magnitude (3 ch)
      - Local high-pass variance (noise inconsistency proxy, 3 ch)
    Returns a 3-scale feature pyramid matching encoder strides (/4, /8, /16).
    """

    def __init__(self, out_channels: tuple[int, int, int] = (48, 96, 192)):
        super().__init__()
        kernels = torch.from_numpy(srm_kernels())  # (5, 1, 5, 5)
        self.register_buffer("srm_weight", kernels)

        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32) / 4.0
        sobel_y = sobel_x.t()
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))

        self.bayar = BayarConv2d(in_channels=3, out_channels=6, kernel_size=5)

        # Total forensic channels = 15 (SRM) + 6 (Bayar) + 3 (FFT HP) + 3 (Sobel) + 3 (NoiseVar) = 30
        c1, c2, c3 = out_channels
        self.stage1 = nn.Sequential(
            nn.Conv2d(30, c1, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.GELU(),
            nn.Conv2d(c1, c1, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.GELU(),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.GELU(),
            nn.Conv2d(c2, c2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.GELU(),
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.GELU(),
            nn.Conv2d(c3, c3, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.GELU(),
        )

    def _fft_highpass(self, x: torch.Tensor) -> torch.Tensor:
        """Differentiable 2D FFT radial high-pass residual (suppresses low-freq content)."""
        # Run FFT in float32 for AMP compatibility
        orig_dtype = x.dtype
        xf = x.float()
        _, _, h, w = xf.shape
        fft = torch.fft.fftshift(torch.fft.fft2(xf), dim=(-2, -1))
        fy = torch.linspace(-1.0, 1.0, h, device=xf.device, dtype=torch.float32)
        fx = torch.linspace(-1.0, 1.0, w, device=xf.device, dtype=torch.float32)
        yy, xx = torch.meshgrid(fy, fx, indexing="ij")
        rad = torch.sqrt(yy * yy + xx * xx)
        hp_mask = (rad >= 0.22).float().view(1, 1, h, w)
        rec = torch.fft.ifft2(torch.fft.ifftshift(fft * hp_mask, dim=(-2, -1))).real
        return rec.to(orig_dtype)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, c, h, w = x.shape
        # SRM residuals per channel -> (B, 15, H, W)
        x_flat = x.reshape(b * c, 1, h, w)
        srm_out = F.conv2d(x_flat, self.srm_weight, padding=2).reshape(b, c * 5, h, w)
        srm_out = torch.clamp(srm_out, -3.0, 3.0)

        # Bayar constrained prediction error -> (B, 6, H, W)
        bayar_out = torch.clamp(self.bayar(x), -3.0, 3.0)

        # FFT high-pass -> (B, 3, H, W)
        fft_hp = torch.clamp(self._fft_highpass(x), -3.0, 3.0)

        # Sobel edge magnitude per channel -> (B, 3, H, W)
        gx = F.conv2d(x_flat, self.sobel_x, padding=1).reshape(b, c, h, w)
        gy = F.conv2d(x_flat, self.sobel_y, padding=1).reshape(b, c, h, w)
        sobel_mag = torch.sqrt(gx * gx + gy * gy + 1e-6)

        # Local high-pass variance (noise inconsistency proxy) -> (B, 3, H, W)
        hp_abs = fft_hp.abs()
        loc_mean = F.avg_pool2d(hp_abs, kernel_size=7, stride=1, padding=3)
        loc_sq = F.avg_pool2d(hp_abs * hp_abs, kernel_size=7, stride=1, padding=3)
        noise_std = torch.sqrt((loc_sq - loc_mean * loc_mean).clamp(min=1e-6))

        forensic_in = torch.cat([srm_out, bayar_out, fft_hp, sobel_mag, noise_std], dim=1)
        f1 = self.stage1(forensic_in)  # /4
        f2 = self.stage2(f1)           # /8
        f3 = self.stage3(f2)           # /16
        return f1, f2, f3
