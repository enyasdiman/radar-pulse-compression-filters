import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python.src import (  # noqa: E402
    barker_code, design_matched_filter, evaluate_compressed_pulse, get_window, lfm_chirp,
    matched_filter_fft, matched_filter_overlap_save, matched_filter_time_domain, mismatch_snr_loss_db,
)

FS, BW, TP = 20e6, 10e6, 20e-6


class PulseCompressionTests(unittest.TestCase):
    def setUp(self):
        _, self.s = lfm_chirp(BW, TP, FS)

    def test_lfm_unweighted_pslr(self):
        w = get_window("rect", len(self.s))
        y = matched_filter_fft(self.s, self.s, w)
        h = design_matched_filter(self.s, w)
        m = evaluate_compressed_pulse(y, self.s, h, fs=FS, bandwidth=BW)
        self.assertAlmostEqual(m["pslr_db"], -13.26, delta=0.5)

    def test_barker13_pslr(self):
        _, b = barker_code(13)
        y = np.abs(matched_filter_time_domain(b, b))
        pslr = 20 * np.log10(np.sort(y)[-2] / y.max())
        self.assertAlmostEqual(pslr, 20 * np.log10(1 / 13), places=6)
        self.assertAlmostEqual(pslr, -22.28, delta=0.01)

    def test_matched_filter_has_zero_loss(self):
        h = design_matched_filter(self.s)
        self.assertAlmostEqual(mismatch_snr_loss_db(self.s, h), 0.0, places=9)

    def test_window_loss_is_positive_and_bounded(self):
        for name in ("hamming", "blackman", "taylor"):
            h = design_matched_filter(self.s, get_window(name, len(self.s)))
            loss = mismatch_snr_loss_db(self.s, h)
            self.assertGreater(loss, 0.0)
            self.assertLess(loss, 3.0)

    def test_fft_equals_time_domain(self):
        rng = np.random.default_rng(3)
        x = rng.standard_normal(3000) + 1j * rng.standard_normal(3000)
        w = get_window("hamming", len(self.s))
        ref = matched_filter_time_domain(x, self.s, w)
        np.testing.assert_allclose(matched_filter_fft(x, self.s, w), ref, atol=1e-9)
        np.testing.assert_allclose(matched_filter_overlap_save(x, self.s, w), ref, atol=1e-9)

    def test_processing_gain(self):
        y = matched_filter_fft(self.s, self.s)
        gain = np.max(np.abs(y)) ** 2 / (np.sum(np.abs(self.s) ** 2))
        self.assertAlmostEqual(gain, np.sum(np.abs(self.s) ** 2), places=6)


if __name__ == "__main__":
    unittest.main()
