"""Reproduce every figure and metric of the pulse-compression study.

Usage (from repo root):  python python/run_experiments.py
"""
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import spectrogram

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from python.src import (  # noqa: E402
    ambiguity_function,
    barker_code,
    design_matched_filter,
    doppler_cut_response,
    evaluate_compressed_pulse,
    frank_code,
    get_window,
    lfm_chirp,
    matched_filter_fft,
    matched_filter_overlap_save,
    matched_filter_time_domain,
    nlfm_chirp,
)

FIG = ROOT / "docs" / "figures"
RES = ROOT / "results"
FIG.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white",
                     "savefig.facecolor": "white", "axes.grid": True,
                     "grid.alpha": 0.3, "font.size": 10})
DPI = 300

FS, BW, TP = 20e6, 10e6, 20e-6  # sample rate, bandwidth, pulse width (BT = 200)


def db(x, floor=-120.0):
    return np.maximum(20 * np.log10(np.abs(x) + 1e-30), floor)


def compress(s, win):
    h = design_matched_filter(s, win)
    y = matched_filter_fft(s, s, win)
    return y, h


def fig1(s, t):
    rng = np.random.default_rng(7)
    n_rx, delay = 2000, 900
    snr_db = -5.0
    rx = np.zeros(n_rx, complex)
    rx[delay:delay + len(s)] += s
    sigma = np.sqrt(10 ** (-snr_db / 10) / 2)
    rx += sigma * (rng.standard_normal(n_rx) + 1j * rng.standard_normal(n_rx))
    win = get_window("taylor", len(s), nbar=5, sll_db=35)
    y = matched_filter_overlap_save(rx, s, win, mode="same")
    fig, ax = plt.subplots(2, 2, figsize=(12, 7))
    ax[0, 0].plot(t * 1e6, s.real, label="I")
    ax[0, 0].plot(t * 1e6, s.imag, label="Q", alpha=0.7)
    ax[0, 0].set(title="LFM chirp (B=10 MHz, T=20 µs, BT=200)", xlabel="t [µs]", ylabel="amplitude")
    ax[0, 0].legend()
    f, tt, S = spectrogram(s, FS, nperseg=64, noverlap=56, return_onesided=False)
    ax[0, 1].pcolormesh(tt * 1e6, np.fft.fftshift(f) / 1e6, 10 * np.log10(np.fft.fftshift(S, 0) + 1e-12), shading="auto")
    ax[0, 1].set(title="Spectrogram (linear frequency sweep)", xlabel="t [µs]", ylabel="f [MHz]")
    ax[1, 0].plot(np.arange(n_rx) / FS * 1e6, db(rx / np.max(np.abs(rx))), lw=0.6)
    ax[1, 0].set(title=f"Received echo, SNR = {snr_db:.0f} dB (target buried)", xlabel="t [µs]", ylabel="dB (norm.)")
    ax[1, 1].plot(np.arange(n_rx) / FS * 1e6, db(y / np.max(np.abs(y))), lw=0.8, color="C3")
    ax[1, 1].set(title="After Taylor-weighted matched filter", xlabel="t [µs]", ylabel="dB (norm.)", ylim=(-60, 3))
    peak = int(np.argmax(np.abs(y)))
    ax[1, 1].axvline(peak / FS * 1e6, color="k", ls=":", lw=0.8)
    gain = float(10 * np.log10(BW * TP))
    fig.suptitle(f"Pulse compression chain – ideal processing gain 10·log10(BT) = {gain:.1f} dB", y=1.0)
    fig.tight_layout()
    fig.savefig(FIG / "01_lfm_matched_filter_chain.png", dpi=DPI)
    plt.close(fig)
    est_delay = peak - len(s) // 2 + 0  # 'same' mode centre alignment
    return {"detected_peak_sample": peak, "true_center_sample": delay + len(s) // 2,
            "ideal_processing_gain_db": gain}


CONFIGS = [("Unweighted", "rect", {}), ("Hamming", "hamming", {}), ("Blackman", "blackman", {}),
           ("Chebyshev -45", "chebyshev", {"sll_db": 45}), ("Taylor -35", "taylor", {"sll_db": 35}),
           ("Taylor -45", "taylor", {"sll_db": 45})]


def fig2(s):
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    table = {}
    base_w = None
    for label, name, kw in CONFIGS:
        w = get_window(name, len(s), **kw)
        y, h = compress(s, w)
        m = evaluate_compressed_pulse(y, s, h, fs=FS, bandwidth=BW)
        if base_w is None:
            base_w = m["width_3db_samples"]
        m["broadening_factor"] = m["width_3db_samples"] / base_w
        table[label] = {k: float(v) for k, v in m.items()}
        yn = db(y / np.max(np.abs(y)), -90)
        c = len(y) // 2
        tau = (np.arange(len(y)) - c) / FS * 1e6
        ax[0].plot(tau, yn, lw=1, label=f"{label} (PSLR {m['pslr_db']:.1f} dB)")
        ax[1].plot(tau, yn, lw=1.2)
    ax[0].set(title="Compressed pulse, full span", xlabel="delay [µs]", ylabel="dB", ylim=(-90, 3), xlim=(-20, 20))
    ax[0].legend(fontsize=8, loc="upper right")
    ax[1].set(title="Mainlobe zoom", xlabel="delay [µs]", ylabel="dB", ylim=(-60, 3), xlim=(-1.2, 1.2))
    fig.tight_layout()
    fig.savefig(FIG / "02_sidelobe_suppression_windows.png", dpi=DPI)
    plt.close(fig)
    return table


def fig3(s):
    sll = np.arange(20, 56, 5)
    rows = []
    rect_w = None
    for L in sll:
        w = get_window("taylor", len(s), nbar=5, sll_db=float(L))
        y, h = compress(s, w)
        m = evaluate_compressed_pulse(y, s, h, fs=FS, bandwidth=BW)
        rows.append(m)
        if rect_w is None:
            pass
    y0, h0 = compress(s, get_window("rect", len(s)))
    m0 = evaluate_compressed_pulse(y0, s, h0, fs=FS, bandwidth=BW)
    bw = [r["width_3db_samples"] / m0["width_3db_samples"] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    ax[0].plot(sll, [r["pslr_db"] for r in rows], "o-", label="PSLR")
    ax[0].plot(sll, [r["islr_db"] for r in rows], "s-", label="ISLR")
    ax[0].set(title="Taylor SLL sweep: sidelobe metrics", xlabel="design SLL [dB]", ylabel="dB")
    ax[0].legend()
    ax[1].plot(sll, [r["snr_loss_db"] for r in rows], "o-", color="C3")
    ax[1].set(title="Mismatch SNR loss", xlabel="design SLL [dB]", ylabel="loss [dB]")
    ax[2].plot([r["snr_loss_db"] for r in rows], [r["pslr_db"] for r in rows], "o-", color="C2")
    for L, r in zip(sll, rows):
        ax[2].annotate(f"-{L}", (r["snr_loss_db"], r["pslr_db"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    for label, name, kw in CONFIGS[:5]:
        w = get_window(name, len(s), **kw)
        y, h = compress(s, w)
        m = evaluate_compressed_pulse(y, s, h, fs=FS, bandwidth=BW)
        ax[2].scatter(m["snr_loss_db"], m["pslr_db"], marker="x", s=50)
        ax[2].annotate(label, (m["snr_loss_db"], m["pslr_db"]), fontsize=7, xytext=(3, -9), textcoords="offset points")
    ax[2].set(title="PSLR vs SNR-loss trade-off", xlabel="SNR loss [dB]", ylabel="PSLR [dB]")
    fig.tight_layout()
    fig.savefig(FIG / "03_pslr_vs_snrloss_tradeoff.png", dpi=DPI)
    plt.close(fig)
    return {"taylor_sweep": [{"sll_db": int(L), "pslr_db": float(r["pslr_db"]), "islr_db": float(r["islr_db"]),
                              "snr_loss_db": float(r["snr_loss_db"]), "broadening": float(b)}
                             for L, r, b in zip(sll, rows, bw)]}


def fig4():
    fs = 20e6
    _, lfm = lfm_chirp(BW, TP, fs)
    _, bk = barker_code(13, samples_per_chip=16, fs=fs)
    _, fr = frank_code(8, samples_per_chip=6, fs=fs)
    sigs = [("LFM chirp (BT=200)", lfm), ("13-bit Barker", bk), ("Frank code (64 chips)", fr)]
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    out = {}
    for i, (name, sig) in enumerate(sigs):
        T = len(sig) / fs
        fd = np.linspace(-2.0 / T, 2.0 / T, 81)
        tau, fd_, chi = ambiguity_function(sig, fs, fd)
        im = ax[0, i].pcolormesh(tau * 1e6, fd_ / 1e3, 20 * np.log10(chi + 1e-6), vmin=-40, vmax=0, shading="auto")
        ax[0, i].set(title=name, xlabel="delay [µs]", ylabel="Doppler [kHz]")
        k0 = int(np.argmin(np.abs(fd_)))
        ax[1, i].plot(tau * 1e6, 20 * np.log10(chi[k0] + 1e-6), label="zero-Doppler cut")
        t0 = int(np.argmin(np.abs(tau)))
        ax[1, i].plot(fd_ / 1e5, 20 * np.log10(chi[:, t0] + 1e-6), label="zero-delay cut (x: Doppler [100 kHz])")
        ax[1, i].set(ylim=(-60, 3), xlabel="delay [µs] / Doppler [100 kHz]", ylabel="dB")
        ax[1, i].legend(fontsize=7)
        out[name] = {"duration_us": T * 1e6,
                     "zero_delay_gain_db_at_half_1_over_T": float(20 * np.log10(chi[np.argmin(np.abs(fd_ - 0.5 / T)), t0] + 1e-9))}
    fig.colorbar(im, ax=ax[0, :], label="|χ| [dB]", shrink=0.8)
    fig.savefig(FIG / "04_ambiguity_functions_comparison.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    # LFM range-Doppler coupling
    _, lfm = lfm_chirp(BW, TP, FS)
    fd = np.linspace(-2e5, 2e5, 9)
    g, dt, _ = doppler_cut_response(lfm, FS, fd)
    out["lfm_range_doppler_coupling"] = {"fd_hz": fd.tolist(), "peak_gain_db": [float(v) for v in g],
                                         "delay_shift_us": [float(v * 1e6) for v in dt],
                                         "theory_delay_shift_us": [float(-f * TP / BW * 1e6) for f in fd]}
    return out


def fig5():
    p = RES / "cpp_benchmark.json"
    cpp = json.loads(p.read_text())["results"] if p.exists() else []
    M = 1024
    Ns = [1024, 4096, 16384, 65536]
    s = np.exp(1j * np.pi / M * (np.arange(M) - M / 2) ** 2)
    w = get_window("hamming", M)
    rng = np.random.default_rng(0)
    td, os_, sp = [], [], []
    from scipy.signal import fftconvolve
    h = design_matched_filter(s, w)
    for N in Ns:
        x = rng.standard_normal(N) + 1j * rng.standard_normal(N)
        t0 = time.perf_counter(); matched_filter_time_domain(x, s, w); td.append((time.perf_counter() - t0) * 1e6)
        t0 = time.perf_counter(); matched_filter_overlap_save(x, s, w); os_.append((time.perf_counter() - t0) * 1e6)
        t0 = time.perf_counter(); fftconvolve(x, h); sp.append((time.perf_counter() - t0) * 1e6)
    cd = [r["direct_us"] for r in cpp if r["M"] == M]
    cf = [r["overlap_save_us"] for r in cpp if r["M"] == M]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].loglog(Ns, td, "o-", label="Python time-domain FIR")
    ax[0].loglog(Ns, os_, "s-", label="Python overlap-save")
    ax[0].loglog(Ns, sp, "^-", label="SciPy fftconvolve")
    if cd:
        ax[0].loglog(Ns, cd, "o--", label="C++17 direct FIR")
        ax[0].loglog(Ns, cf, "s--", label="C++17 radix-2 overlap-save")
    ax[0].set(title=f"Execution time, M = {M} taps", xlabel="N (samples)", ylabel="time [µs]")
    ax[0].legend(fontsize=8)
    for name, v in [("Py time-domain", td), ("Py overlap-save", os_), ("SciPy", sp), ("C++ direct", cd), ("C++ FFT", cf)]:
        if v:
            ax[1].semilogx(Ns, np.array(Ns) / np.array(v), "o-", label=name)
    ax[1].set(title="Throughput", xlabel="N (samples)", ylabel="MSPS")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "05_cpp_vs_python_throughput.png", dpi=DPI)
    plt.close(fig)
    return {"M": M, "N": Ns, "python_time_domain_us": td, "python_overlap_save_us": os_, "scipy_us": sp,
            "cpp_direct_us": cd, "cpp_overlap_save_us": cf}


def codes_metrics():
    out = {}
    _, bk = barker_code(13)
    h = design_matched_filter(bk)
    y = matched_filter_time_domain(bk, bk)
    m = np.abs(y)
    pk = m.max()
    side = np.sort(m)[::-1]
    out["barker13_pslr_db"] = float(20 * np.log10(side[1] / pk)) if len(side) > 1 else None
    out["barker13_pslr_theory_db"] = float(20 * np.log10(1 / 13))
    nl = nlfm_chirp(BW, TP, FS)[1]
    y2, h2 = compress(nl, get_window("rect", len(nl)))
    m2 = evaluate_compressed_pulse(y2, nl, h2, fs=FS, bandwidth=BW)
    out["nlfm_unweighted_matched"] = {k: float(v) for k, v in m2.items()}
    return out


if __name__ == "__main__":
    t, s = lfm_chirp(BW, TP, FS)
    summary = {"setup": {"fs_hz": FS, "bandwidth_hz": BW, "pulse_width_s": TP, "bt_product": BW * TP}}
    summary["fig1"] = fig1(s, t)
    summary["windows"] = fig2(s)
    summary["tradeoff"] = fig3(s)
    summary["ambiguity"] = fig4()
    summary["throughput"] = fig5()
    summary["codes"] = codes_metrics()
    (RES / "metrics_summary.json").write_text(json.dumps(summary, indent=2))
    print("done")
    for k, v in summary["windows"].items():
        print(f"{k:16s} PSLR {v['pslr_db']:7.2f}  ISLR {v['islr_db']:7.2f}  loss {v['snr_loss_db']:5.2f}  bw x{v['broadening_factor']:.2f}")
    print(summary["codes"]["barker13_pslr_db"], summary["fig1"])
