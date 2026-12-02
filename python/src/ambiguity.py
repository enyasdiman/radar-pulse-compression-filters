"""
2D Delay-Doppler Radar Ambiguity Function & Doppler Tolerance Analysis
======================================================================

Computes the narrowband Woodward Ambiguity Function:
    chi(tau, f_d) = (1 / E_s) * integral s(t) * conj(s(t - tau)) * exp(j * 2 * pi * f_d * t) dt

Normalized such that |chi(0, 0)| = 1 (0 dB).
"""

from __future__ import annotations

from typing import Optional, Tuple
import numpy as np
from .matched_filter import matched_filter_fft


def ambiguity_function(
    tx_pulse: np.ndarray,
    fs: float,
    doppler_freqs_hz: np.ndarray,
    max_delay_sec: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute normalized 2D Delay-Doppler ambiguity magnitude |chi(tau, f_d)|.

    Parameters
    ----------
    tx_pulse : np.ndarray, shape (M,)
        Complex baseband radar waveform s[n].
    fs : float
        Sampling rate in Hz.
    doppler_freqs_hz : np.ndarray, shape (K,)
        Vector of Doppler frequency shifts f_d in Hz.
    max_delay_sec : float, optional
        Maximum one-sided delay |tau| to retain (defaults to full pulse duration T).

    Returns
    -------
    delays_sec : np.ndarray, shape (L_tau,)
        Two-sided delay axis tau in seconds, centered at 0.
    doppler_freqs_hz : np.ndarray, shape (K,)
        Doppler shift axis f_d in Hz.
    chi_mag : np.ndarray, shape (K, L_tau)
        Normalized ambiguity magnitude |chi(tau, f_d)| in [0, 1].
    """
    s = np.asarray(tx_pulse, dtype=np.complex128)
    m_samples = len(s)
    if m_samples < 2:
        raise ValueError("tx_pulse must have at least 2 samples.")

    energy = float(np.vdot(s, s).real)
    if energy <= 0.0:
        raise ValueError("tx_pulse must have positive energy.")

    t = (np.arange(m_samples, dtype=np.float64) - 0.5 * (m_samples - 1)) / fs
    dopplers = np.asarray(doppler_freqs_hz, dtype=np.float64)

    n_lin = 2 * m_samples - 1
    n_fft = 1 << int(np.ceil(np.log2(n_lin)))
    h_conj_rev_fft = np.fft.fft(np.conj(s[::-1]), n_fft)

    # Vectorized Doppler modulation across all K Doppler bins: shape (K, M)
    doppler_phasors = np.exp(1j * 2.0 * np.pi * dopplers[:, None] * t[None, :])
    s_doppler = s[None, :] * doppler_phasors

    # Batched FFT cross-correlation along delay axis
    y_full = np.fft.ifft(np.fft.fft(s_doppler, n_fft, axis=1) * h_conj_rev_fft[None, :], axis=1)[:, :n_lin]
    chi_mag = np.abs(y_full) / energy

    lags = np.arange(-(m_samples - 1), m_samples, dtype=np.float64)
    delays_sec = lags / fs

    if max_delay_sec is not None:
        mask = np.abs(delays_sec) <= max_delay_sec
        delays_sec = delays_sec[mask]
        chi_mag = chi_mag[:, mask]

    return delays_sec, dopplers, chi_mag


def doppler_cut_response(
    tx_pulse: np.ndarray,
    fs: float,
    doppler_freqs_hz: np.ndarray,
    window: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate matched/mismatched filter peak gain and apparent range-delay shift
    across target Doppler shifts `doppler_freqs_hz`.

    Returns
    -------
    peak_gain_db : np.ndarray, shape (K,)
        Peak output magnitude in dB relative to zero-Doppler peak (<= 0 dB for unweighted MF).
    peak_delay_shift_sec : np.ndarray, shape (K,)
        Apparent time-of-arrival shift tau_peak(f_d) in seconds (demonstrating LFM
        range-Doppler coupling delta_tau = -f_d * T / B for an up-chirp).
    pslr_vs_doppler_db : np.ndarray, shape (K,)
        Degraded PSLR in dB at each Doppler frequency.
    """
    s = np.asarray(tx_pulse, dtype=np.complex128)
    m_samples = len(s)
    t = (np.arange(m_samples, dtype=np.float64) - 0.5 * (m_samples - 1)) / fs
    dopplers = np.asarray(doppler_freqs_hz, dtype=np.float64)

    ref_out = matched_filter_fft(s, s, window=window, mode="full")
    ref_peak = float(np.max(np.abs(ref_out)))
    lags_sec = np.arange(-(m_samples - 1), m_samples, dtype=np.float64) / fs

    peak_gain_db = np.empty(len(dopplers), dtype=np.float64)
    peak_delay_shift_sec = np.empty(len(dopplers), dtype=np.float64)
    pslr_db = np.empty(len(dopplers), dtype=np.float64)

    for idx, fd in enumerate(dopplers):
        rx_fd = s * np.exp(1j * 2.0 * np.pi * fd * t)
        y = matched_filter_fft(rx_fd, s, window=window, mode="full")
        mag = np.abs(y)
        pk_i = int(np.argmax(mag))
        pk_val = float(mag[pk_i])
        peak_gain_db[idx] = 20.0 * np.log10(max(pk_val, 1e-30) / ref_peak)
        peak_delay_shift_sec[idx] = lags_sec[pk_i]

        # Local first nulls around shifted peak
        l_i = pk_i - 1
        while l_i > 0 and mag[l_i - 1] <= mag[l_i]:
            l_i -= 1
        r_i = pk_i + 1
        while r_i + 1 < len(mag) and mag[r_i + 1] <= mag[r_i]:
            r_i += 1
        sl = np.concatenate((mag[: max(0, l_i)], mag[min(len(mag), r_i + 1) :]))
        pslr_db[idx] = 20.0 * np.log10(max(float(np.max(sl)), 1e-30) / pk_val) if len(sl) else -np.inf

    return peak_gain_db, peak_delay_shift_sec, pslr_db
