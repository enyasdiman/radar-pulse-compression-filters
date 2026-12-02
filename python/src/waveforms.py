"""
Radar Pulse Compression Waveforms
=================================

Implements complex baseband transmit waveforms for pulsed radar systems:
- Linear Frequency Modulation (LFM) Up/Down Chirp
- Non-Linear Frequency Modulation (NLFM) via Stationary Phase Group-Delay Shaping
  (Taylor-shaped PSD and Cosine-Squared-on-Pedestal PSD, constant modulus |s[n]| = 1)
- Binary Phase-Shift Keying (BPSK) Barker Codes (2, 3, 4, 5, 7, 11, 13 chips)
- Polyphase Frank Code (L^2 chips) and P4 Code (arbitrary N_c chips)
"""

from __future__ import annotations

from typing import Literal, Tuple
import numpy as np
from .windows import taylor_window


BARKER_SEQUENCES = {
    2: [1, -1],
    3: [1, 1, -1],
    4: [1, 1, -1, 1],
    5: [1, 1, 1, -1, 1],
    7: [1, 1, 1, -1, -1, 1, -1],
    11: [1, 1, 1, -1, -1, -1, 1, -1, -1, 1, -1],
    13: [1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1],
}


def lfm_chirp(
    bandwidth: float,
    pulse_width: float,
    fs: float,
    direction: Literal["up", "down"] = "up",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a unit-modulus complex baseband LFM chirp s(t) = exp(j * pi * k * t^2).

    Parameters
    ----------
    bandwidth : float
        Sweep bandwidth B in Hz (B > 0).
    pulse_width : float
        Pulse duration T in seconds (T > 0).
    fs : float
        Complex baseband sampling rate in Hz (must satisfy fs >= bandwidth).
    direction : {'up', 'down'}, default 'up'
        Sweep direction: 'up' sweeps [-B/2, +B/2]; 'down' sweeps [+B/2, -B/2].

    Returns
    -------
    t : np.ndarray, shape (M,)
        Zero-centered sample time vector in seconds, [-T/2, +T/2].
    s : np.ndarray, shape (M,), complex128
        Complex baseband LFM waveform with |s[n]| == 1.
    """
    if bandwidth <= 0 or pulse_width <= 0 or fs <= 0:
        raise ValueError("bandwidth, pulse_width, and fs must all be positive.")
    if fs < bandwidth:
        raise ValueError(f"Complex sampling rate fs ({fs} Hz) must be >= bandwidth ({bandwidth} Hz).")
    if direction not in ("up", "down"):
        raise ValueError("direction must be 'up' or 'down'.")

    m_samples = int(round(pulse_width * fs))
    if m_samples < 4:
        raise ValueError("Pulse has too few samples (M < 4); increase pulse_width or fs.")

    t = (np.arange(m_samples, dtype=np.float64) - 0.5 * (m_samples - 1)) / fs
    sign = 1.0 if direction == "up" else -1.0
    chirp_rate = sign * (bandwidth / pulse_width)
    phase = np.pi * chirp_rate * (t ** 2)
    return t, np.exp(1j * phase)


def nlfm_chirp(
    bandwidth: float,
    pulse_width: float,
    fs: float,
    spectrum_shape: Literal["taylor", "cosine_squared"] = "taylor",
    nbar: int = 5,
    sll_db: float = 35.0,
    pedestal: float = 0.08,
    direction: Literal["up", "down"] = "up",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Synthesize a constant-modulus NLFM chirp via the Principle of Stationary Phase.

    For a unit-amplitude FM pulse s(t) = exp(j * phi(t)), stationary phase gives
    |S(f)|^2 proportional to |dT_g(f)/df|. Matched filtering forms R(f) = |S(f)|^2,
    so choosing group-delay derivative dT_g(f)/df proportional to a low-sidelobe
    spectral weight W(f) yields intrinsic sidelobe suppression WITH ZERO receive
    mismatch SNR loss and full high-power amplifier (HPA) saturation efficiency.

    Parameters
    ----------
    bandwidth : float
        Total swept bandwidth B in Hz.
    pulse_width : float
        Pulse duration T in seconds.
    fs : float
        Complex sampling rate in Hz (fs >= bandwidth).
    spectrum_shape : {'taylor', 'cosine_squared'}, default 'taylor'
        Target power spectral density shape |S(f)|^2 over [-B/2, +B/2].
    nbar : int, default 5
        Number of nearly constant-level sidelobes for 'taylor' PSD shaping.
    sll_db : float, default 35.0
        Target sidelobe level (positive or negative dB) for 'taylor' PSD shaping.
    pedestal : float, default 0.08
        Pedestal height c in W(f) = c + (1 - c) * cos^2(pi * f / B) for 'cosine_squared'.
    direction : {'up', 'down'}, default 'up'
        Frequency sweep direction.

    Returns
    -------
    t : np.ndarray, shape (M,)
        Zero-centered time vector in seconds.
    s : np.ndarray, shape (M,), complex128
        Unit-modulus NLFM pulse (|s[n]| == 1).
    """
    if bandwidth <= 0 or pulse_width <= 0 or fs < bandwidth:
        raise ValueError("Invalid bandwidth, pulse_width, or fs (require fs >= bandwidth > 0).")

    m_samples = int(round(pulse_width * fs))
    t = (np.arange(m_samples, dtype=np.float64) - 0.5 * (m_samples - 1)) / fs

    # High-resolution frequency grid for inverting group delay T_g(f) -> f_inst(t)
    n_grid = max(16384, 8 * m_samples)
    f_grid = np.linspace(-0.5 * bandwidth, 0.5 * bandwidth, n_grid)

    if spectrum_shape == "taylor":
        psd_weight = taylor_window(n_grid, nbar=nbar, sll_db=abs(sll_db))
    elif spectrum_shape == "cosine_squared":
        if not (0.0 < pedestal <= 1.0):
            raise ValueError("pedestal must be in (0, 1].")
        psd_weight = pedestal + (1.0 - pedestal) * (np.cos(np.pi * f_grid / bandwidth) ** 2)
    else:
        raise ValueError("spectrum_shape must be 'taylor' or 'cosine_squared'.")

    # Cumulative integral of W(f) gives monotonic group delay T_g(f) in [-T/2, +T/2]
    df = f_grid[1] - f_grid[0]
    cum_int = np.zeros(n_grid, dtype=np.float64)
    cum_int[1:] = np.cumsum(0.5 * (psd_weight[:-1] + psd_weight[1:]) * df)
    cum_int /= cum_int[-1]  # normalize to [0, 1]
    t_span = t[-1] - t[0] if m_samples > 1 else pulse_width
    tg_f = t[0] + cum_int * t_span

    # Invert T_g(f) to obtain instantaneous frequency f_i(t)
    f_inst = np.interp(t, tg_f, f_grid)
    if direction == "down":
        f_inst = -f_inst

    # Integrate 2*pi*f_i(t) via trapezoidal rule to obtain continuous phase phi(t)
    dt = 1.0 / fs
    phase = np.zeros(m_samples, dtype=np.float64)
    phase[1:] = 2.0 * np.pi * np.cumsum(0.5 * (f_inst[:-1] + f_inst[1:]) * dt)
    # Remove mean phase for symmetry
    phase -= phase[m_samples // 2]
    return t, np.exp(1j * phase)


def barker_code(
    length: int = 13,
    samples_per_chip: int = 1,
    fs: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a BPSK Barker-coded radar waveform.

    A discrete N_c-chip Barker sequence has peak aperiodic autocorrelation N_c and
    peak sidelobe magnitude <= 1, yielding PSLR = 20 * log10(1 / N_c)
    (-22.28 dB for the maximal 13-bit Barker code).

    Parameters
    ----------
    length : int, default 13
        Barker code length in {2, 3, 4, 5, 7, 11, 13}.
    samples_per_chip : int, default 1
        Oversampling factor (samples per subpulse chip).
    fs : float, default 1.0
        Sampling rate in Hz (used to construct time axis t).

    Returns
    -------
    t : np.ndarray, shape (length * samples_per_chip,)
        Zero-centered sample time vector in seconds.
    s : np.ndarray, shape (length * samples_per_chip,), complex128
        Complex baseband BPSK Barker waveform (+1+0j / -1+0j).
    """
    if length not in BARKER_SEQUENCES:
        raise ValueError(f"Unsupported Barker length {length}. Valid lengths: {sorted(BARKER_SEQUENCES)}")
    if samples_per_chip < 1:
        raise ValueError("samples_per_chip must be >= 1.")

    chips = np.array(BARKER_SEQUENCES[length], dtype=np.complex128)
    s = np.repeat(chips, samples_per_chip)
    m_samples = len(s)
    t = (np.arange(m_samples, dtype=np.float64) - 0.5 * (m_samples - 1)) / fs
    return t, s


def frank_code(
    l_steps: int = 8,
    samples_per_chip: int = 1,
    fs: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate an N_c = L^2 polyphase Frank code.

    Phase of chip (p, q) for p, q in {0, ..., L-1} is phi_{p,q} = (2*pi / L) * p * q.

    Parameters
    ----------
    l_steps : int, default 8
        Number of frequency steps L (total code length N_c = L^2).
    samples_per_chip : int, default 1
        Samples per subpulse chip.
    fs : float, default 1.0
        Sampling rate in Hz.

    Returns
    -------
    t : np.ndarray, shape (L^2 * samples_per_chip,)
        Zero-centered time axis in seconds.
    s : np.ndarray, complex128
        Unit-modulus polyphase Frank waveform.
    """
    if l_steps < 2:
        raise ValueError("l_steps must be >= 2.")
    if samples_per_chip < 1:
        raise ValueError("samples_per_chip must be >= 1.")

    p = np.arange(l_steps)[:, None]
    q = np.arange(l_steps)[None, :]
    phases = (2.0 * np.pi / l_steps) * (p * q)
    chips = np.exp(1j * phases.ravel())
    s = np.repeat(chips, samples_per_chip)
    m_samples = len(s)
    t = (np.arange(m_samples, dtype=np.float64) - 0.5 * (m_samples - 1)) / fs
    return t, s


def p4_code(
    n_chips: int = 64,
    samples_per_chip: int = 1,
    fs: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a polyphase P4 code (chirp-derived discrete polyphase sequence).

    Phase of chip n in {0, ..., N_c - 1} is:
        phi[n] = (pi / N_c) * n^2 - pi * n

    Unlike the Frank code, P4 works for any integer length N_c and exhibits
    significantly higher Doppler tolerance due to smooth quadratic phase progression.

    Parameters
    ----------
    n_chips : int, default 64
        Number of chips N_c >= 4.
    samples_per_chip : int, default 1
        Samples per subpulse chip.
    fs : float, default 1.0
        Sampling rate in Hz.

    Returns
    -------
    t : np.ndarray, shape (N_c * samples_per_chip,)
        Zero-centered time axis in seconds.
    s : np.ndarray, complex128
        Unit-modulus polyphase P4 waveform.
    """
    if n_chips < 4:
        raise ValueError("n_chips must be >= 4.")
    if samples_per_chip < 1:
        raise ValueError("samples_per_chip must be >= 1.")

    n = np.arange(n_chips, dtype=np.float64)
    phases = (np.pi / n_chips) * (n ** 2) - np.pi * n
    chips = np.exp(1j * phases)
    s = np.repeat(chips, samples_per_chip)
    m_samples = len(s)
    t = (np.arange(m_samples, dtype=np.float64) - 0.5 * (m_samples - 1)) / fs
    return t, s
