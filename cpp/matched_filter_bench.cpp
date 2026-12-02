// Benchmark: direct time-domain FIR matched filter vs. FFT overlap-save (C++17).
// Usage: matched_filter_bench [output.json]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "radix2_fft.hpp"

using radar::cplx;

static std::vector<cplx> make_chirp(std::size_t m) {
    std::vector<cplx> s(m);
    const double k = 1.0 / static_cast<double>(m);  // BT = M/2 style sweep
    for (std::size_t i = 0; i < m; ++i) {
        const double t = static_cast<double>(i) - 0.5 * static_cast<double>(m - 1);
        s[i] = std::polar(1.0, M_PI * k * t * t);
    }
    return s;
}

// h[n] = w[n] * conj(s[M-1-n]) with a Hamming weighting.
static std::vector<cplx> make_filter(const std::vector<cplx>& s) {
    const std::size_t m = s.size();
    std::vector<cplx> h(m);
    for (std::size_t n = 0; n < m; ++n) {
        const double w = 0.54 - 0.46 * std::cos(2.0 * M_PI * static_cast<double>(n) / static_cast<double>(m - 1));
        h[n] = w * std::conj(s[m - 1 - n]);
    }
    return h;
}

static std::vector<cplx> conv_direct(const std::vector<cplx>& x, const std::vector<cplx>& h) {
    const std::size_t n = x.size(), m = h.size();
    std::vector<cplx> y(n + m - 1, cplx(0, 0));
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t k = 0; k < m; ++k) y[i + k] += x[i] * h[k];
    return y;
}

static std::vector<cplx> conv_overlap_save(const std::vector<cplx>& x, const std::vector<cplx>& h) {
    const std::size_t n = x.size(), m = h.size();
    const std::size_t L = radar::next_pow2(4 * m);
    const std::size_t B = L - m + 1;
    std::vector<cplx> H(L, cplx(0, 0));
    std::copy(h.begin(), h.end(), H.begin());
    radar::fft(H, false);
    std::vector<cplx> y(n + m - 1, cplx(0, 0));
    std::vector<cplx> blk(L);
    // Pad x with m-1 leading zeros and enough trailing zeros for the tail.
    const std::size_t total = n + m - 1;
    for (std::size_t start = 0; start < total; start += B) {
        for (std::size_t i = 0; i < L; ++i) {
            const long idx = static_cast<long>(start) + static_cast<long>(i) - static_cast<long>(m - 1);
            blk[i] = (idx >= 0 && idx < static_cast<long>(n)) ? x[idx] : cplx(0, 0);
        }
        radar::fft(blk, false);
        for (std::size_t i = 0; i < L; ++i) blk[i] *= H[i];
        radar::fft(blk, true);
        for (std::size_t i = m - 1; i < L && start + (i - (m - 1)) < total; ++i) y[start + i - (m - 1)] = blk[i];
    }
    return y;
}

template <class F>
static double time_us(F&& f, int reps) {
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
        const auto t0 = std::chrono::high_resolution_clock::now();
        f();
        const auto t1 = std::chrono::high_resolution_clock::now();
        best = std::min(best, std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    return best;
}

int main(int argc, char** argv) {
    const std::string out = argc > 1 ? argv[1] : "cpp_benchmark.json";
    std::mt19937_64 rng(1234);
    std::normal_distribution<double> nd(0.0, 1.0);

    const std::vector<std::size_t> Ns = {1024, 4096, 16384, 65536};
    const std::vector<std::size_t> Ms = {256, 1024, 4096};

    std::FILE* fp = std::fopen(out.c_str(), "w");
    if (!fp) return 1;
    std::fprintf(fp, "{\n  \"compiler\": \"g++ -O3 -std=c++17\",\n  \"results\": [\n");
    bool first = true;
    volatile double sink = 0.0;
    for (auto M : Ms) {
        const auto s = make_chirp(M);
        const auto h = make_filter(s);
        for (auto N : Ns) {
            if (N < M) continue;
            std::vector<cplx> x(N);
            for (auto& v : x) v = cplx(nd(rng), nd(rng));
            const int reps_d = (static_cast<double>(N) * M > 5e7) ? 1 : 3;
            std::vector<cplx> yd, yf;
            const double t_direct = time_us([&] { yd = conv_direct(x, h); sink += yd[0].real(); }, reps_d);
            const double t_fft = time_us([&] { yf = conv_overlap_save(x, h); sink += yf[0].real(); }, 5);
            double max_err = 0.0;
            for (std::size_t i = 0; i < yd.size(); ++i) max_err = std::max(max_err, std::abs(yd[i] - yf[i]));
            std::printf("N=%zu M=%zu direct=%.1fus fft=%.1fus speedup=%.1fx err=%.2e\n", N, M, t_direct, t_fft,
                        t_direct / t_fft, max_err);
            std::fprintf(fp,
                         "%s    {\"N\": %zu, \"M\": %zu, \"direct_us\": %.2f, \"overlap_save_us\": %.2f, "
                         "\"speedup\": %.3f, \"fft_throughput_msps\": %.3f, \"max_abs_error\": %.3e}",
                         first ? "" : ",\n", N, M, t_direct, t_fft, t_direct / t_fft,
                         static_cast<double>(N) / t_fft, max_err);
            first = false;
        }
    }
    std::fprintf(fp, "\n  ]\n}\n");
    std::fclose(fp);
    return 0;
}
