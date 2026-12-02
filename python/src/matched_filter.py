"""
Time-Domain and Frequency-Domain Matched / Mismatched Radar Filters
===================================================================

Implements:
1. Reference Filter Synthesis: h[n] = w[M-1-n] * conj(s[M-1-n])
2. Direct Time-Domain FIR Convolution: O(N * M) exact reference filter
3. Single-Block Radix-2 FFT Fast Convolution: O(L * log2(L))
4. Streaming Overlap-Save FFT Fast Convolution: O(N * log2(N_fft)) for long PRIs
"""

from __future__ import annotations

from typing import Literal, Optional
import numpy as np


FilterMode = Literal["full", "same", "valid"]


def _slice_mode(y_full: np.ndarray, n_rx: int, m_taps: int, mode: FilterMode) -> np.ndarray:
    """Slice linear convolution output of length (n_rx + m_taps - 1) to requested mode."""
    if mode == "full":
        return y_full
    if mode == "same":
        start = (m_taps - 1) // 2
        return y_full[start : start + n_rx]
    if mode == "valid":
        if n_rx < m_taps:
            raise ValueError("mode='valid' requires len(rx_signal) >= len(tx_pulse).")
        return y_full[m_taps - 1 : n_rx]
    raise ValueError(f"Unsupported mode '{mode}'. Choose from 'full', 'same', 'valid'.")


def design_matched_filter(
    tx_pulse: np.ndarray,
    window: Optional[np.ndarray] = None,
    normalize_energy: bool = False,
) -> np.ndarray:
    """
    Construct causal FIR matched (or windowed mismatched) filter taps of length M:
        h[n] = w[M - 1 - n] * conj(s[M - 1 - n]),   n = 0, ..., M - 1

    When `normalize_energy=True`, scales `h` so sum(|h[n]|^2) == 1 (unit white-noise
    power gain, preserving input noise variance sigma_n^2 at filter output).
    """
    s = np.asarray(tx_pulse, dtype=np.complex128)
    m_taps = len(s)
    if m_taps == 0:
        raise ValueError("tx_pulse must be non-empty.")

    if window is None:
        h = np.conj(s[::-1])
    else:
        w = np.asarray(window, dtype=np.float64)
        if len(w) != m_taps:
            raise ValueError(f"window length ({len(w)}) must match tx_pulse length ({m_taps}).")
        h = w[::-1] * np.conj(s[::-1])

    if normalize_energy:
        norm = np.linalg.norm(h)
        if norm > 0.0:
            h = h / norm
    return h


def matched_filter_time_domain(
    rx_signal: np.ndarray,
    tx_pulse: np.ndarray,
    window: Optional[np.ndarray] = None,
    normalize_energy: bool = False,
    mode: FilterMode = "full",
) -> np.ndarray:
    """
    Apply direct time-domain FIR matched/mismatched filtering:
        y[n] = sum_{k=0}^{M-1} h[k] * x[n - k]
    """
    x = np.asarray(rx_signal, dtype=np.complex128)
    h = design_matched_filter(tx_pulse, window=window, normalize_energy=normalize_energy)
    y_full = np.convolve(x, h, mode="full")
    return _slice_mode(y_full, len(x), len(h), mode)


def matched_filter_fft(
    rx_signal: np.ndarray,
    tx_pulse: np.ndarray,
    window: Optional[np.ndarray] = None,
    normalize_energy: bool = False,
    mode: FilterMode = "full",
) -> np.ndarray:
    """
    Apply single-block Radix-2 zero-padded FFT fast convolution matched filtering.
    """
    x = np.asarray(rx_signal, dtype=np.complex128)
    h = design_matched_filter(tx_pulse, window=window, normalize_energy=normalize_energy)
    n_lin = len(x) + len(h) - 1
    n_fft = 1 << int(np.ceil(np.log2(max(1, n_lin))))
    y_full = np.fft.ifft(np.fft.fft(x, n_fft) * np.fft.fft(h, n_fft))[:n_lin]
    return _slice_mode(y_full, len(x), len(h), mode)


def matched_filter_overlap_save(
    rx_signal: np.ndarray,
    tx_pulse: np.ndarray,
    window: Optional[np.ndarray] = None,
    fft_size: Optional[int] = None,
    normalize_energy: bool = False,
    mode: FilterMode = "full",
) -> np.ndarray:
    """
    Apply block-based Overlap-Save FFT fast convolution matched filtering.

    Ideal for real-time radar range-gate streaming where N_rx >> M_taps.
    Each FFT block of length `L = fft_size` (power of two, L >= 2^ceil(log2(2*M)))
    discards `M - 1` circularly aliased prefix samples and retains `B = L - M + 1`
    exact linear convolution samples.
    """
    x = np.asarray(rx_signal, dtype=np.complex128)
    h = design_matched_filter(tx_pulse, window=window, normalize_energy=normalize_energy)
    n_rx = len(x)
    m_taps = len(h)
    n_lin = n_rx + m_taps - 1

    if fft_size is None:
        # Optimal rule-of-thumb block size ~ 4*M rounded up to next power of 2
        fft_size = 1 << int(np.ceil(np.log2(max(8, 4 * m_taps))))
    else:
        if fft_size <= m_taps - 1:
            raise ValueError(f"fft_size ({fft_size}) must be >= len(tx_pulse) ({m_taps}).")

    step = fft_size - m_taps + 1
    h_fft = np.fft.fft(h, fft_size)

    # Pad input with (M - 1) leading zeros and trailing zeros to cover full linear conv
    x_padded = np.concatenate(
        (
            np.zeros(m_taps - 1, dtype=np.complex128),
            x,
            np.zeros(m_taps - 1 + fft_size, dtype=np.complex128),
        )
    )

    y_full = np.empty(n_lin, dtype=np.complex128)
    written = 0
    pos = 0
    while written < n_lin:
        block = x_padded[pos : pos + fft_size]
        y_blk = np.fft.ifft(np.fft.fft(block, fft_size) * h_fft)
        valid = y_blk[m_taps - 1 :]  # length == step
        take = min(step, n_lin - written)
        y_full[written : written + take] = valid[:take]
        written += take
        pos += step

    return _slice_mode(y_full, n_rx, m_taps, mode)
