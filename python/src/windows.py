"""
Sidelobe Suppression Window Functions for Mismatched Pulse Compression
======================================================================

Implements symmetric radar weighting windows w[n] (n = 0, ..., M-1):
- Rectangular (Unweighted Matched Filter, 0 dB SNR loss, -13.26 dB PSLR)
- Hann (Raised Cosine)
- Hamming (Pedestal Cosine, ~-42.7 dB PSLR, 1.34 dB SNR loss)
- Blackman (Three-term Cosine, ~-58.2 dB PSLR, 2.37 dB SNR loss)
- Dolph-Chebyshev (Exact equiripple sidelobes via Chebyshev polynomial DFT)
- Taylor Window (nbar, SLL_dB: industry-standard SAR & pulsed-Doppler weighting
  that eliminates Dolph-Chebyshev edge impulses while minimizing mainlobe broadening)
"""

from __future__ import annotations

from typing import Dict
import numpy as np


def rectangular_window(m_samples: int) -> np.ndarray:
    """Return an M-point rectangular (unweighted) window."""
    if m_samples < 1:
        raise ValueError("m_samples must be >= 1.")
    return np.ones(m_samples, dtype=np.float64)


def hann_window(m_samples: int) -> np.ndarray:
    """Return a symmetric M-point Hann window: w[n] = 0.5 - 0.5*cos(2*pi*n/(M-1))."""
    if m_samples < 1:
        raise ValueError("m_samples must be >= 1.")
    if m_samples == 1:
        return np.ones(1, dtype=np.float64)
    n = np.arange(m_samples, dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * n / (m_samples - 1))


def hamming_window(m_samples: int) -> np.ndarray:
    """Return a symmetric M-point Hamming window: w[n] = 0.54 - 0.46*cos(2*pi*n/(M-1))."""
    if m_samples < 1:
        raise ValueError("m_samples must be >= 1.")
    if m_samples == 1:
        return np.ones(1, dtype=np.float64)
    n = np.arange(m_samples, dtype=np.float64)
    return 0.54 - 0.46 * np.cos(2.0 * np.pi * n / (m_samples - 1))


def blackman_window(m_samples: int) -> np.ndarray:
    """Return a symmetric M-point three-term Blackman window."""
    if m_samples < 1:
        raise ValueError("m_samples must be >= 1.")
    if m_samples == 1:
        return np.ones(1, dtype=np.float64)
    n = np.arange(m_samples, dtype=np.float64)
    theta = 2.0 * np.pi * n / (m_samples - 1)
    return 0.42 - 0.50 * np.cos(theta) + 0.08 * np.cos(2.0 * theta)


def chebyshev_window(m_samples: int, sll_db: float = 40.0) -> np.ndarray:
    """
    Compute a symmetric M-point Dolph-Chebyshev window for target attenuation `sll_db`.

    Synthesized directly from the DFT of the (M-1)-th order Chebyshev polynomial
    T_{M-1}(beta * cos(pi * k / M)), normalized to unit peak.

    Note: For large M and modest attenuation (< 45 dB), Dolph-Chebyshev concentrates
    disproportionate energy into the boundary samples w[0], w[M-1] to enforce strict
    equiripple sidelobes across all frequencies. In radar pulse compression, this
    boundary impulse increases ENBW (SNR loss) — motivating the Taylor window.
    """
    if m_samples < 1:
        raise ValueError("m_samples must be >= 1.")
    if m_samples == 1:
        return np.ones(1, dtype=np.float64)

    atten = abs(float(sll_db))
    if atten <= 0.0:
        raise ValueError("sll_db must be non-zero.")

    order = m_samples - 1
    beta = np.cosh(np.arccosh(10.0 ** (atten / 20.0)) / order)
    k = np.arange(m_samples, dtype=np.float64)
    x = beta * np.cos(np.pi * k / m_samples)

    p = np.empty(m_samples, dtype=np.complex128)
    gt_pos = x > 1.0
    lt_neg = x < -1.0
    mid = ~(gt_pos | lt_neg)

    p[gt_pos] = np.cosh(order * np.arccosh(x[gt_pos]))
    parity = -1.0 if (m_samples % 2 == 0) else 1.0
    p[lt_neg] = parity * np.cosh(order * np.arccosh(-x[lt_neg]))
    p[mid] = np.cos(order * np.arccos(x[mid]))

    if m_samples % 2 == 1:
        w = np.real(np.fft.fft(p))
        half = (m_samples + 1) // 2
        w = np.concatenate((w[half - 1 : 0 : -1], w[:half]))
    else:
        p_shifted = p * np.exp(1j * (np.pi / m_samples) * k)
        w = np.real(np.fft.fft(p_shifted))
        half = m_samples // 2 + 1
        w = np.concatenate((w[half - 1 : 0 : -1], w[1:half]))

    return w / np.max(w)


def taylor_window(m_samples: int, nbar: int = 5, sll_db: float = 35.0) -> np.ndarray:
    """
    Compute a symmetric M-point Taylor window (Carrara, Goodman & Majewski formulation).

    Maintains `nbar` nearly constant sidelobes adjacent to the mainlobe at `-|sll_db|`
    followed by a monotonic 1/f (-6 dB/octave) sidelobe roll-off, avoiding the edge
    discontinuities of Dolph-Chebyshev windows.

    Parameters
    ----------
    m_samples : int
        Window length M >= 1.
    nbar : int, default 5
        Number of nearly constant-level sidelobes adjacent to the mainlobe (nbar >= 2).
    sll_db : float, default 35.0
        Desired peak sidelobe level in dB (accepts either +35.0 or -35.0).

    Returns
    -------
    w : np.ndarray, shape (M,), float64
        Unnormalized Taylor weights (mean weight == 1.0, symmetric).
    """
    if m_samples < 1:
        raise ValueError("m_samples must be >= 1.")
    if nbar < 2:
        raise ValueError("nbar must be >= 2.")
    if m_samples == 1:
        return np.ones(1, dtype=np.float64)

    sll = abs(float(sll_db))
    if sll <= 0.0:
        raise ValueError("sll_db must be non-zero.")

    eta = 10.0 ** (sll / 20.0)
    a_param = np.arccosh(eta) / np.pi
    sigma_sq = (nbar ** 2) / (a_param ** 2 + (nbar - 0.5) ** 2)

    fm = np.zeros(nbar - 1, dtype=np.float64)
    i_idx = np.arange(1, nbar, dtype=np.float64)
    zeros_sq = sigma_sq * (a_param ** 2 + (i_idx - 0.5) ** 2)

    for idx in range(nbar - 1):
        m_val = float(idx + 1)
        m_sq = m_val * m_val
        num = np.prod(1.0 - m_sq / zeros_sq)
        j_other = i_idx[i_idx != m_val]
        den = np.prod(1.0 - m_sq / (j_other ** 2))
        sign = 1.0 if ((idx + 1) % 2 == 1) else -1.0
        fm[idx] = 0.5 * sign * (num / den)

    k = np.arange(m_samples, dtype=np.float64)
    xi = (k - 0.5 * m_samples + 0.5) / m_samples
    w = np.ones(m_samples, dtype=np.float64)
    for idx in range(nbar - 1):
        m_val = float(idx + 1)
        w += 2.0 * fm[idx] * np.cos(2.0 * np.pi * m_val * xi)
    return w


def get_window(
    name: str,
    m_samples: int,
    nbar: int = 5,
    sll_db: float = 35.0,
) -> np.ndarray:
    """Factory helper to generate any supported radar window by name."""
    key = name.strip().lower().replace("_", "-")
    if key in ("rect", "rectangular", "boxcar", "unweighted"):
        return rectangular_window(m_samples)
    if key == "hann":
        return hann_window(m_samples)
    if key == "hamming":
        return hamming_window(m_samples)
    if key == "blackman":
        return blackman_window(m_samples)
    if key in ("chebyshev", "dolph-chebyshev", "chebwin"):
        return chebyshev_window(m_samples, sll_db=sll_db)
    if key == "taylor":
        return taylor_window(m_samples, nbar=nbar, sll_db=sll_db)
    raise ValueError(f"Unknown window '{name}'.")


def window_metrics(w: np.ndarray) -> Dict[str, float]:
    """
    Compute theoretical window performance metrics:
    - coherent_gain: (1/M) * sum(w) / max(w)
    - enbw_bins: M * sum(w^2) / (sum(w))^2  (Equivalent Noise Bandwidth in DFT bins)
    - snr_loss_db: 10 * log10(enbw_bins)    (Processing Gain Loss >= 0 dB)
    """
    w_arr = np.asarray(w, dtype=np.float64)
    m_samples = len(w_arr)
    sum_w = float(np.sum(w_arr))
    sum_w2 = float(np.sum(w_arr ** 2))
    enbw = (m_samples * sum_w2) / (sum_w ** 2)
    snr_loss_db = 10.0 * np.log10(enbw)
    coherent_gain = sum_w / (m_samples * float(np.max(np.abs(w_arr))))
    return {
        "coherent_gain": coherent_gain,
        "enbw_bins": enbw,
        "snr_loss_db": snr_loss_db,
    }
