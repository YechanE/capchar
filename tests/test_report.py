"""P7 분석 (analysis/report.py): 참값을 아는 합성 유지 구간 표로 감도·히스테리시스·반복성·크로스토크 계산을 확인한다."""

import pathlib
import tempfile
import unittest

import numpy as np
import pandas as pd

from analysis.report import characterize, mock_truth, neighbors, plot_crosstalk, plot_curves

STEPS = (0.5, 1.0, 2.0, 1.0, 0.5)


def synthetic(sens=0.05, eta=0.2, noise=0.0, cycles=3, xt=0.06, seed=0):
    """sim/mock_cap.py와 같은 히스테리시스 모델로 만든 summary 표."""
    rng = np.random.default_rng(seed)
    rows = []
    for taxel in range(1, 17):
        S = sens * (1 + 0.01 * taxel)
        for cyc in range(cycles):
            peak = 0.0
            for k, f in enumerate(STEPS):
                branch = "unload" if f < peak else "load"
                peak = max(peak, f)
                F = f + rng.normal(0, 0.01)                       # 실제 힘은 목표와 조금 다름
                f_eff = F + (eta * (peak - F) * F / peak if branch == "unload" else 0.0)
                d = S * f_eff + rng.normal(0, noise)
                ch = {f"d{j:02d}": (d if j == taxel - 1 else d * xt if j in neighbors(taxel - 1) else 0.0)
                      for j in range(16)}
                rows.append(dict(taxel=taxel, cycle=float(cyc), attempt=taxel * 10 + cyc, step=k, branch=branch,
                                 target_N=f, F_mean=F, F_std=0.01, n_ft=500, C0_pF=10.0, C_pF=10 * (1 + d),
                                 dC_rel=d, crosstalk_max=xt, n_cap=8, **ch))
    return pd.DataFrame(rows)


class ReportTests(unittest.TestCase):
    def test_sensitivity_and_hysteresis_match_model(self):
        ch, mat = characterize(synthetic(eta=0.2, noise=0.0))
        np.testing.assert_allclose(ch["sens_pct_per_N"], [5.0 * (1 + 0.01 * t) for t in ch["taxel"]], rtol=1e-6)
        # 0.5·1·2 N 계단, η = 0.2 → 1 N에서 η·(2−1)·1/2² = 5 %FS가 최대
        np.testing.assert_allclose(ch["hyst_pctFS"], 5.0, atol=0.15)
        self.assertTrue((ch["nonlin_pctFS"] < 0.01).all())
        self.assertTrue((ch["repeat_pctFS"] < 0.5).all())

    def test_no_hysteresis(self):
        ch, _ = characterize(synthetic(eta=0.0))
        self.assertTrue((ch["hyst_pctFS"] < 0.05).all())

    def test_repeatability_reflects_noise(self):
        quiet, _ = characterize(synthetic(noise=0.0, cycles=5))
        noisy, _ = characterize(synthetic(noise=0.002, cycles=5))       # FS ≈ 0.1 → 2 %FS 잡음 (1σ)
        self.assertLess(quiet["repeat_pctFS"].max(), 0.5)
        self.assertTrue(1.0 < noisy["repeat_pctFS"].median() < 5.0)

    def test_crosstalk_matrix(self):
        _, mat = characterize(synthetic(xt=0.06))
        np.testing.assert_allclose(np.diag(mat), 1.0, atol=1e-9)
        for i in range(16):
            for j in range(16):
                if i != j:
                    self.assertAlmostEqual(mat[i, j], 0.06 if j in neighbors(i) else 0.0, places=6)

    def test_single_cycle_load_only(self):
        s = synthetic(cycles=1)
        s = s[s["branch"] == "load"]
        ch, _ = characterize(s)
        self.assertTrue(ch["hyst_pctFS"].isna().all())
        self.assertTrue(ch["repeat_pctFS"].isna().all())               # 회차 1번이면 반복성 없음

    def test_mock_truth(self):
        meta = {"mock_truth": {"cap_sens_per_N": [0.05] * 16, "pitch_m": 0.006, "cap_sigma_m": 0.0025,
                               "cap_hysteresis": 0.2}}
        t = mock_truth(meta, STEPS)
        self.assertAlmostEqual(t["hyst_pctFS"], 5.0)
        self.assertAlmostEqual(t["matrix"][0, 1], np.exp(-36 / (2 * 2.5 ** 2)))
        self.assertIsNone(mock_truth({}, STEPS))

    def test_figures(self):
        s = synthetic()
        ch, mat = characterize(s)
        with tempfile.TemporaryDirectory() as d:
            plot_curves(s, ch, pathlib.Path(d) / "c.png")
            plot_crosstalk(mat, pathlib.Path(d) / "x.png")
            self.assertGreater((pathlib.Path(d) / "c.png").stat().st_size, 20000)
            self.assertGreater((pathlib.Path(d) / "x.png").stat().st_size, 20000)


if __name__ == "__main__":
    unittest.main()
