# Radar Pulse Compression & Sidelobe Suppression Filters

Matched-filter pulse compression for radar, implemented and benchmarked in **Python**, **C++17** and **MATLAB**: LFM / NLFM / Barker / Frank / P4 waveforms, Hamming / Blackman / Dolph-Chebyshev / Taylor mismatched filters, ambiguity-function analysis and a C++ FFT overlap-save benchmark.

> 🇹🇷 Turkish technical report: [`docs/TECHNICAL_REPORT_TR.md`](docs/TECHNICAL_REPORT_TR.md)

![chain](docs/figures/01_lfm_matched_filter_chain.png)

*A chirp buried at −5 dB SNR is recovered with 23 dB of ideal processing gain (10·log10 BT, BT = 200).*

## Theory in 30 seconds

For a received signal `s(t)` in white noise the filter maximizing output SNR is the matched filter (Cauchy–Schwarz):

$$h(t) = s^*(t_0 - t), \qquad \mathrm{SNR}_{max} = \frac{2E}{N_0}$$

An LFM pulse `s(t) = exp(jπ(B/T)t²)` compresses by ≈ `BT` and has a `sinc`-like response with PSLR ≈ −13.26 dB. A weighting window `w` trades sidelobes for mainlobe width and SNR:

$$L_{mismatch} = 10\log_{10}\frac{\sum|s|^2\,\sum|h|^2}{\left|\sum_k s_k h_{M-1-k}\right|^2} \ge 0$$

## Results (LFM, B = 10 MHz, T = 20 µs, fs = 20 MHz)

| Filter | PSLR [dB] | ISLR [dB] | SNR loss [dB] | 3 dB width vs. unweighted |
|---|---:|---:|---:|---:|
| Unweighted (matched) | −13.33 | −9.71 | 0.00 | 1.00× |
| Hamming | −42.27 | −26.71 | 1.35 | 1.47× |
| Blackman | −47.10 | −28.24 | 2.38 | 1.86× |
| Dolph-Chebyshev (−45) | −40.82 | −23.75 | 1.25 | 1.43× |
| Taylor (n̄=5, −35) | −34.15 | −24.21 | 0.93 | 1.34× |
| Taylor (n̄=5, −45) | −42.78 | −26.70 | 1.33 | 1.47× |
| **NLFM (Taylor spectrum), no window** | **−32.47** | −23.27 | **0.00** | — |
| 13-bit Barker | −22.28 | – | – | – |

![windows](docs/figures/02_sidelobe_suppression_windows.png)
![tradeoff](docs/figures/03_pslr_vs_snrloss_tradeoff.png)

Key takeaways:
* Each additional 5 dB of Taylor sidelobe suppression costs roughly 0.15–0.27 dB SNR and 5–9 % mainlobe width.
* **NLFM** gets −32 dB sidelobes with **zero** mismatch loss because the weighting is built into the waveform.
* The measured Doppler-induced range shift of the LFM peak matches theory `Δτ = −f_d·T/B` exactly (0.4 µs at 200 kHz), with only −0.18 dB peak loss, hence LFM's Doppler tolerance.

![ambiguity](docs/figures/04_ambiguity_functions_comparison.png)

## Performance (g++ -O3, complex double, M = 4096 taps)

| N samples | Direct FIR | Radix-2 overlap-save | Speed-up |
|---:|---:|---:|---:|
| 4 096 | 11.1 ms | 2.7 ms | 4.2× |
| 16 384 | 47.2 ms | 5.1 ms | 9.3× |
| 65 536 | 186.6 ms | 14.3 ms | 13.0× |

C++ FFT vs. direct max absolute difference ≤ 7.4e-11 (sums of 4096 unit-magnitude terms). The simple radix-2 FFT here is intentionally dependency-free; SciPy (pocketfft) is faster on small sizes. See [`results/cpp_benchmark.json`](results/cpp_benchmark.json).

![throughput](docs/figures/05_cpp_vs_python_throughput.png)

## Repository layout

```
python/src/        waveforms, windows, matched_filter, metrics, ambiguity
python/run_experiments.py   regenerates every figure + results/metrics_summary.json
cpp/               radix2_fft.hpp, matched_filter_bench.cpp  (+ CMakeLists.txt)
matlab/            pulse_compression_demo.m, taylor_window.m
tests/             unittest suite
docs/              figures + Turkish technical report
```

## Quickstart

```bash
pip install -r requirements.txt
python python/run_experiments.py          # figures + metrics
python -m unittest discover -s tests      # 6 tests

g++ -O3 -std=c++17 -Icpp cpp/matched_filter_bench.cpp -o mfb && ./mfb results/cpp_benchmark.json
# or: cmake -S . -B build && cmake --build build
```

MATLAB: run `matlab/pulse_compression_demo.m` (verified on **MATLAB R2025b** with zero external toolbox dependencies; Taylor window matches SciPy to `3.3e-16`).

## Notes & limitations
* Metrics are measured on a 8× sinc-interpolated, noise-free point-target response.
* Chebyshev/Taylor PSLR on a *sampled* LFM falls slightly short of the nominal design SLL because of the finite time-bandwidth product and spectral ripple (Fresnel).

License: MIT
