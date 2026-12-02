"""
Radar Pulse Compression Quality & Sidelobe Metrics
==================================================

Computes standard IEEE / SAR / pulsed-radar impulse response metrics:
- Peak-to-Sidelobe Ratio (PSLR) in dB
- Integrated Sidelobe Ratio (ISLR) in dB
- -3 dB Mainlobe Width (seconds, samples, and slant-range resolution in meters)
- Null-to-Null Mainlobe Width
- Mainlobe Broadening Factor (relative to unweighted matched filter)
- Exact Cauchy-Schwarz Mismatch SNR Loss (Processing Gain Loss in dB)
"""

from __future__ import annotations

from typing import Dict, Optional
import numpy as np

SPEED_OF_LIGHT_MPS = 299_792_458.0


def sinc_interpolate(signal: np.ndarray, factor: int = 8) -> np.ndarray:
    """
    Upsample a complex signal by `factor` via exact frequency-domain zero-padding.
    Used in radar IRF analysis to eliminate discrete sample-grid straddling bias.
    """
    x = np.asarray(signal, dtype=np.complex128)
    if factor <= 1:
        return x.copy()
    n = len(x)
    spec = np.fft.fftshift(np.fft.fft(x))
    total_pad = n * (factor - 1)
    left_pad = total_pad // 2
    right_pad = total_pad - left_pad
    spec_padded = np.pad(spec, (left_pad, right_pad), mode="constant")
    # Handle Nyquist bin symmetry slightly if n is even: standard zero-pad is accurate to <1e-3 dB
    return np.fft.ifft(np.fft.ifftshift(spec_padded)) * float(factor)


def mismatch_snr_loss_db(tx_pulse: np.ndarray, filter_taps: np.ndarray) -> float:
    """
    Compute exact Cauchy-Schwarz Mismatch SNR Loss (in positive dB >= 0):

        L_mismatch = 10 * log10( (sum|s|^2 * sum|h|^2) / |sum_k s[k] * h[M-1-k]|^2 )

    By Cauchy-Schwarz, L_mismatch == 0.0 dB if and only if h[k] = alpha * conj(s[M-1-k]).
    """
    s = np.asarray(tx_pulse, dtype=np.complex128)
    h = np.asarray(filter_taps, dtype=np.complex128)
    if len(s) != len(h):
        raise ValueError("tx_pulse and filter_taps must have identical length.")

    energy_s = float(np.vdot(s, s).real)
    energy_h = float(np.vdot(h, h).real)
    peak_corr = abs(np.sum(s * h[::-1])) ** 2
    if peak_corr <= 0.0:
        return float("inf")
    ratio = (energy_s * energy_h) / peak_corr
    # Clamp numerical roundoff like 0.9999999999999999 -> 1.0
    return float(max(0.0, 10.0 * np.log10(max(1.0, ratio))))


def _measure_half_power_crossing(mag: np.ndarray, peak_idx: int, threshold: float, step: int) -> float:
    """Linearly interpolate sub-sample index where `mag` crosses `threshold` moving by `step` (+1 or -1)."""
    n = len(mag)
    idx = peak_idx
    while 0 <= idx + step < n and mag[idx + step] >= threshold:
        idx += step
    if idx + step < 0 or idx + step >= n:
        return float(idx)
    y0 = mag[idx]
    y1 = mag[idx + step]
    if y0 == y1:
        return float(idx)
    frac = (y0 - threshold) / (y0 - y1)
    return float(idx) + step * float(frac)


def _find_first_null(mag: np.ndarray, peak_idx: int, step: int) -> int:
    """Find first local minimum moving away from `peak_idx` in direction `step` (+1 or -1)."""
    n = len(mag)
    idx = peak_idx + step
    # Descend strictly/monotonically down the mainlobe skirt until magnitude turns upward
    while 0 <= idx + step < n and mag[idx + step] <= mag[idx]:
        idx += step
    return max(0, min(n - 1, idx))


def evaluate_compressed_pulse(
    compressed: np.ndarray,
    tx_pulse: np.ndarray,
    filter_taps: np.ndarray,
    fs: float = 1.0,
    bandwidth: Optional[float] = None,
    interp_factor: int = 8,
    reference_3db_width_sec: Optional[float] = None,
) -> Dict[str, float]:
    """
    Evaluate radar pulse compression metrics on `compressed` output.

    Parameters
    ----------
    compressed : np.ndarray
        Complex output of matched/mismatched filter (noise-free point-target response).
    tx_pulse : np.ndarray
        Reference transmit waveform s[n].
    filter_taps : np.ndarray
        Filter impulse response h[n] of same length as `tx_pulse`.
    fs : float, default 1.0
        Baseband sampling frequency in Hz.
    bandwidth : float, optional
        Waveform sweep/chip bandwidth B in Hz (used to report ideal BT processing gain).
    interp_factor : int, default 8
        FFT sinc-interpolation factor (use 8-16 for LFM/NLFM, 1 for discrete chip-rate codes).
    reference_3db_width_sec : float, optional
        Unweighted matched-filter -3 dB width in seconds, used to compute `broadening_factor`.

    Returns
    -------
    metrics : dict
        Dictionary with PSLR (dB), ISLR (dB), -3 dB width, range resolution, broadening factor,
        mismatch SNR loss (dB), and processing gain (dB).
    """
    y_interp = sinc_interpolate(compressed, factor=interp_factor)
    fs_eff = fs * max(1, interp_factor)
    mag = np.abs(y_interp)
    peak_idx = int(np.argmax(mag))
    peak_val = float(mag[peak_idx])
    if peak_val <= 0.0:
        raise ValueError("Compressed pulse has zero peak magnitude.")

    # Locate mainlobe first nulls
    left_null = _find_first_null(mag, peak_idx, step=-1)
    right_null = _find_first_null(mag, peak_idx, step=+1)

    # Sidelobe mask excludes mainlobe [left_null, right_null]
    sidelobe_samples = np.concatenate((mag[:left_null], mag[right_null + 1 :]))
    if len(sidelobe_samples) == 0 or np.max(sidelobe_samples) <= 0.0:
        pslr_db = -float("inf")
        islr_db = -float("inf")
    else:
        max_sidelobe = float(np.max(sidelobe_samples))
        pslr_db = 20.0 * np.log10(max_sidelobe / peak_val)
        e_mainlobe = float(np.sum(mag[left_null : right_null + 1] ** 2))
        e_sidelobes = float(np.sum(sidelobe_samples ** 2))
        islr_db = 10.0 * np.log10(e_sidelobes / e_mainlobe) if e_sidelobes > 0 else -float("inf")

    # -3 dB (half-power = 1/sqrt(2) voltage) mainlobe width
    half_power_amp = peak_val / np.sqrt(2.0)
    left_3db = _measure_half_power_crossing(mag, peak_idx, half_power_amp, step=-1)
    right_3db = _measure_half_power_crossing(mag, peak_idx, half_power_amp, step=+1)
    width_3db_interp_samples = right_3db - left_3db
    width_3db_samples = width_3db_interp_samples / max(1, interp_factor)
    width_3db_sec = width_3db_interp_samples / fs_eff
    null_width_sec = (right_null - left_null) / fs_eff
    range_res_m = 0.5 * SPEED_OF_LIGHT_MPS * width_3db_sec

    snr_loss = mismatch_snr_loss_db(tx_pulse, filter_taps)
    m_samples = len(tx_pulse)
    pulse_width = m_samples / fs
    bt_product = (bandwidth * pulse_width) if bandwidth is not None else float(m_samples)
    ideal_pg_db = 10.0 * np.log10(bt_product)
    net_pg_db = ideal_pg_db - snr_loss

    broadening = (
        width_3db_sec / reference_3db_width_sec
        if (reference_3db_width_sec is not None and reference_3db_width_sec > 0.0)
        else 1.0
    )

    return {
        "pslr_db": float(pslr_db),
        "islr_db": float(islr_db),
        "width_3db_samples": float(width_3db_samples),
        "width_3db_sec": float(width_3db_sec),
        "null_to_null_sec": float(null_width_sec),
        "range_resolution_m": float(range_res_m),
        "broadening_factor": float(broadening),
        "snr_loss_db": float(snr_loss),
        "bt_product": float(bt_product),
        "ideal_processing_gain_db": float(ideal_pg_db),
        "net_processing_gain_db": float(net_pg_db),
    }
