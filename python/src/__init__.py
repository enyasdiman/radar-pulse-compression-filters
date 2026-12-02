"""Core DSP modules for radar pulse compression, windowing, and ambiguity analysis."""

from .waveforms import (
    lfm_chirp,
    nlfm_chirp,
    barker_code,
    frank_code,
    p4_code,
)
from .windows import (
    rectangular_window,
    hann_window,
    hamming_window,
    blackman_window,
    chebyshev_window,
    taylor_window,
    get_window,
    window_metrics,
)
from .matched_filter import (
    design_matched_filter,
    matched_filter_time_domain,
    matched_filter_fft,
    matched_filter_overlap_save,
)
from .metrics import (
    sinc_interpolate,
    mismatch_snr_loss_db,
    evaluate_compressed_pulse,
)
from .ambiguity import (
    ambiguity_function,
    doppler_cut_response,
)

__all__ = [
    "lfm_chirp",
    "nlfm_chirp",
    "barker_code",
    "frank_code",
    "p4_code",
    "rectangular_window",
    "hann_window",
    "hamming_window",
    "blackman_window",
    "chebyshev_window",
    "taylor_window",
    "get_window",
    "window_metrics",
    "design_matched_filter",
    "matched_filter_time_domain",
    "matched_filter_fft",
    "matched_filter_overlap_save",
    "sinc_interpolate",
    "mismatch_snr_loss_db",
    "evaluate_compressed_pulse",
    "ambiguity_function",
    "doppler_cut_response",
]
