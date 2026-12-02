"""촉각 센서 모델 (core/tactile_models.py): Cap2Force 계수 CSV, torch 없이 읽는 slip .pt · 초해상 .pt, 파일 검증과 오류 메시지.

ref 2 · ref 3 · tactile_sr 파일(assets/ref_models, Google Drive에서 받은 것)이 있으면 원래 결과와 맞춰 본다:
  - sum16 모델로 261029의 4.1 trial을 다시 계산하면 ref 2 sum16_trials.csv와 같은 RMSE · peak 오차 · bias
  - slip 앙상블(model/ 5개)을 261104 trial_003 두 개에 돌리면 ref 3 slipnet.SlipDetector(진짜 torch)와 프레임마다
    같은 확률 · 판정 (기준값 tests/data/slip_torch_ref.npz, tools/make_slip_reference.py로 만듦)
  - 초해상 검증용 모델 6개가 보고서 31 표본 값을 그대로 내고, 최종 모델 두 개를 예제 로그에 한 프레임씩 돌리면
    tactile_sr StreamingSR(진짜 torch)과 같은 8×8 지도 (기준값 tests/data/sr_torch_ref.npz, tools/make_sr_reference.py)
  - 'Follow drift'(공중에서 기준선 다시 잡기)를 켜면 예제 로그의 헛 접촉이 패키지 오프라인 결과 가까이 준다
"""

import collections
import csv
import importlib.util
import io
import json
import math
import pathlib
import pickle
import sys
import tempfile
import types
import unittest
import zipfile

import numpy as np

from core import tactile_models as tm
from drivers.gw_tactile import ADDRS, CHS, grid_pos, taxel_cells

ROOT = pathlib.Path(__file__).resolve().parents[1]
REF = ROOT / "assets" / "ref_models"
REF2 = REF / "ref2"
REF3 = REF / "ref3"
SR = REF / "sr"
COLS = ("channel", "a_N_per_pF3", "b_N_per_pF2", "c_N_per_pF")


def coef_csv(path, rows, cols=COLS, bom=True):
    with open(path, "w", encoding="utf-8-sig" if bom else "utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)
    return path


def good_rows(board=1):
    return [(f"T{board}_r{k // 4}c{k % 4}_diff", 1.0 + k, 0.1 * k, 3.0 + 0.01 * k) for k in range(16)]


# ── torch 형식(zip) .pt 쓰기: torch 없이, 이름만 같은 가짜 모듈로 pickle 한다 ────────────────
class Tensor:
    def __init__(self, arr):
        self.arr = np.ascontiguousarray(arr)


def write_pt(path, obj, numel_short=0):
    """torch.save(obj)와 같은 zip을 만든다. obj 안의 Tensor = 텐서, numpy 배열 = numpy 배열 그대로."""
    torch = types.ModuleType("torch")
    utils = types.ModuleType("torch._utils")
    storages = {}
    for name in ("FloatStorage", "LongStorage"):
        cls = type(name, (), {"__module__": "torch"})
        setattr(torch, name, cls)
        storages[name] = cls

    def _rebuild_tensor_v2(*a):
        raise AssertionError("not called while writing")
    _rebuild_tensor_v2.__module__ = "torch._utils"
    _rebuild_tensor_v2.__qualname__ = "_rebuild_tensor_v2"
    utils._rebuild_tensor_v2 = _rebuild_tensor_v2
    torch._utils = utils
    blobs = []

    class Storage:
        def __init__(self, arr):
            self.arr = arr

    def reduce_tensor(t):
        stride = tuple(s // t.arr.itemsize for s in t.arr.strides)
        return _rebuild_tensor_v2, (Storage(t.arr), 0, t.arr.shape, stride, False, collections.OrderedDict())

    class P(pickle.Pickler):
        dispatch_table = {Tensor: reduce_tensor}

        def persistent_id(self, o):
            if isinstance(o, Storage):
                blobs.append(o.arr.tobytes()[:o.arr.nbytes - numel_short * o.arr.itemsize])
                kind = storages["FloatStorage" if o.arr.dtype == np.float32 else "LongStorage"]
                return ("storage", kind, str(len(blobs) - 1), "cpu", o.arr.size)
            return None

    saved = {k: sys.modules.get(k) for k in ("torch", "torch._utils")}
    sys.modules["torch"], sys.modules["torch._utils"] = torch, utils
    try:
        buf = io.BytesIO()
        P(buf, protocol=2).dump(obj)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("archive/data.pkl", buf.getvalue())
        z.writestr("archive/byteorder", "little")
        z.writestr("archive/version", "3\n")
        for i, b in enumerate(blobs):
            z.writestr(f"archive/data/{i}", b)
    return path


def cnn_state(seed=0):
    rng = np.random.default_rng(seed)
    st = collections.OrderedDict()
    for i, (cin, cout, _) in enumerate(tm.CNN_LAYERS):
        st[f"f.{i}.0.weight"] = Tensor(rng.normal(0, 0.1, (cout, cin, 5)).astype(np.float32))
        st[f"f.{i}.0.bias"] = Tensor(rng.normal(0, 0.1, cout).astype(np.float32))
        st[f"f.{i}.1.weight"] = Tensor(rng.uniform(0.5, 1.5, cout).astype(np.float32))
        st[f"f.{i}.1.bias"] = Tensor(rng.normal(0, 0.1, cout).astype(np.float32))
        st[f"f.{i}.1.running_mean"] = Tensor(rng.normal(0, 0.1, cout).astype(np.float32))
        st[f"f.{i}.1.running_var"] = Tensor(rng.uniform(0.5, 1.5, cout).astype(np.float32))
        st[f"f.{i}.1.num_batches_tracked"] = Tensor(np.array(100, np.int64))
    st["head.1.weight"] = Tensor(rng.normal(0, 0.1, (3, 64)).astype(np.float32))
    st["head.1.bias"] = Tensor(np.array([2.0, 0.0, 0.0], np.float32))
    return st


def checkpoint(seed=0, **over):
    ck = {"state": cnn_state(seed), "model": "cnn", "win": 60, "amp_norm": True,
          "scale_dx": np.full(16, 20000.0), "scale_dd": np.full(16, 1500.0),
          "channels": [f"r{r}c{c}" for r in range(1, 5) for c in range(1, 5)], "fs": 118.6}
    ck.update(over)
    return {k: v for k, v in ck.items() if v is not None}


def naive_logits(state, z):
    """train_nn.CNN을 정의대로 (BN 따로, 반복문) 계산한다: numpy판의 BN 합치기 · 행렬 곱이 맞는지 보는 기준."""
    h = z.astype(np.float64)
    for i, (cin, cout, d) in enumerate(tm.CNN_LAYERS):
        w, b = state[f"f.{i}.0.weight"].arr, state[f"f.{i}.0.bias"].arr
        L = h.shape[-1]
        hp = np.pad(h, ((0, 0), (2 * d, 2 * d)))
        y = np.array([[b[o] + sum(w[o, c, j] * hp[c, t + j * d] for c in range(cin) for j in range(5))
                       for t in range(L)] for o in range(cout)])
        g, beta = state[f"f.{i}.1.weight"].arr, state[f"f.{i}.1.bias"].arr
        mu, var = state[f"f.{i}.1.running_mean"].arr, state[f"f.{i}.1.running_var"].arr
        y = (y - mu[:, None]) / np.sqrt(var[:, None] + 1e-5) * g[:, None] + beta[:, None]
        h = np.maximum(y, 0)
    return state["head.1.weight"].arr @ h.mean(-1) + state["head.1.bias"].arr


class ForceCSVTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = pathlib.Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_reads_cubics_in_monitor_cell_order(self):
        rows = good_rows()[::-1]                                  # 순서가 섞여 있어도 칸 이름으로 놓는다
        m = tm.load_force_csv(coef_csv(self.d / "c.csv", rows))
        self.assertEqual(m.board, 1)
        self.assertFalse(m.single_taxel)
        self.assertEqual(m.coef.shape, (16, 3))
        self.assertEqual(list(m.coef[5]), [6.0, 0.5, 3.05])     # r1c1 = 칸 5
        s = np.linspace(-0.05, 0.5, 16)
        a, b, c = m.coef.T
        np.testing.assert_allclose(m.forces(s), a * s ** 3 + b * s ** 2 + c * s)
        self.assertAlmostEqual(float(m.total(s)), float(np.sum(a * s ** 3 + b * s ** 2 + c * s)))
        frames = np.tile(s, (5, 1))                               # 여러 프레임을 한 번에
        np.testing.assert_allclose(m.forces(frames)[3], m.forces(s))
        meta = m.meta()
        self.assertEqual(meta["sha256"], tm.file_sha256(self.d / "c.csv"))
        self.assertEqual(meta["coefficients"]["T1_r1c1_diff"], [6.0, 0.5, 3.05])
        self.assertTrue(pathlib.Path(meta["file"]).is_absolute())

    def test_single_taxel_calibration_is_marked(self):
        rows = [r + (0.01, 3000, "1.1") for r in good_rows(2)]
        m = tm.load_force_csv(coef_csv(self.d / "c.csv", rows, COLS + ("rmse_N", "n_samples", "logs"), bom=False))
        self.assertTrue(m.single_taxel)
        self.assertEqual(m.board, 2)

    def test_clear_errors(self):
        rows = good_rows()
        cases = {
            "missing column(s) b_N_per_pF2": coef_csv(self.d / "a.csv", [(r[0], r[1], r[3]) for r in rows],
                                                      ("channel", "a_N_per_pF3", "c_N_per_pF")),
            "is not a GW_Tactile Monitor name": coef_csv(self.d / "b.csv", rows[:15] + [("taxel16", 1, 1, 1)]),
            "appears twice": coef_csv(self.d / "c.csv", rows + [rows[3]]),
            "missing for 2 of 16 taxels: r3c2, r3c3": coef_csv(self.d / "d.csv", rows[:14]),
            "are not numbers": coef_csv(self.d / "e.csv", rows[:15] + [(rows[15][0], "x", 1, 1)]),
            "are not finite": coef_csv(self.d / "f.csv", rows[:15] + [(rows[15][0], "nan", 1, 1)]),
            "more than one board (T1, T2)": coef_csv(self.d / "g.csv", rows[:15] + [("T2_r3c3_diff", 1, 1, 1)]),
        }
        for msg, path in cases.items():
            with self.subTest(msg):
                with self.assertRaises(tm.ModelError) as cm:
                    tm.load_force_csv(path)
                self.assertIn(msg, str(cm.exception))
        with self.assertRaisesRegex(tm.ModelError, "File not found"):
            tm.load_force_csv(self.d / "nope.csv")
        (self.d / "bin.csv").write_bytes(b"\xff\xfe\x00\x81" * 10)
        with self.assertRaisesRegex(tm.ModelError, "not a text CSV"):
            tm.load_force_csv(self.d / "bin.csv")

    def test_monitor_order_follows_taxel_cells(self):
        np.testing.assert_array_equal(tm.monitor_order([]), np.arange(16))
        for rot, mir in ((0, False), (1, False), (3, True)):
            cells = taxel_cells(rot, mir)
            idx = tm.monitor_order(cells)
            for k, (r, c, *_) in enumerate(cells):
                self.assertEqual(idx[r * 4 + c], k)               # 모니터 칸 r·c ← 탁셀 k+1
        np.testing.assert_array_equal(tm.monitor_order(taxel_cells(0, False)), np.arange(16))

    @unittest.skipUnless((REF2 / "261029" / "sync_output" / "4.1_aligned.csv").exists(), "ref 2 파일 없음")
    def test_ref2_sum16_model_reproduces_trial_4_1(self):
        """ref 2 fit_sum16_model.py와 같은 행 선택 · baseline으로 다시 계산하면 sum16_trials.csv의 4.1 줄이 나온다."""
        m = tm.load_force_csv(REF2 / "261029" / "sum16_model_eval" / "sum16_coefficients.csv")
        self.assertFalse(m.single_taxel)
        with open(REF2 / "261029" / "sync_output" / "4.1_aligned.csv", encoding="utf-8-sig") as f:
            rows = [r for r in csv.DictReader(f) if r["row_source"] == "tensile"]
        end = float(rows[-1]["time_s"]) - 0.2
        chans = [f"T1_r{k // 4}c{k % 4}_diff" for k in range(16)]
        rec = []
        for r in rows:
            if float(r["time_s"]) <= end and r["force_N"] and all(r[c] for c in chans):
                rec.append([float(r["force_N"])] + [float(r[c]) for c in chans])
        rec = np.array(rec)
        force, counts = rec[:, 0], rec[:, 1:]
        base = np.median(counts[:max(20, round(len(rec) * 0.1))], axis=0)
        pred = m.total((counts - base) * tm.COUNTS_TO_PF)
        with open(REF2 / "261029" / "sum16_model_eval" / "sum16_trials.csv", encoding="utf-8-sig") as f:
            want = next(r for r in csv.DictReader(f) if r["log"] == "4.1")
        err = pred - force
        pk = int(np.argmax(force))
        self.assertEqual(len(force), int(want["n_samples"]))
        self.assertAlmostEqual(math.sqrt(float(np.mean(err ** 2))), float(want["rmse_N"]), places=4)
        self.assertAlmostEqual(100 * err[pk] / force[pk], float(want["peak_error_pct"]), places=2)
        self.assertAlmostEqual(float(np.mean(err)), float(want["bias_N"]), places=4)

    @unittest.skipUnless((REF2 / "261022").exists(), "ref 2 파일 없음")
    def test_ref2_single_taxel_calibration_loads(self):
        m = tm.load_force_csv(REF2 / "261022" / "calibration_output" / "calibration_coefficients.csv")
        self.assertTrue(m.single_taxel)
        self.assertAlmostEqual(m.coef[0, 0], 7.18509739638)       # T1_r0c0_diff a
        with self.assertRaisesRegex(tm.ModelError, "missing column"):
            tm.load_force_csv(REF2 / "261022" / "offsets_template.csv")


class PtReaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = pathlib.Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_reads_tensors_numpy_arrays_and_values_without_torch(self):
        self.assertNotIn("torch", sys.modules)
        ck = checkpoint()
        got = tm.read_pt(write_pt(self.d / "m.pt", ck))
        self.assertNotIn("torch", sys.modules)
        self.assertEqual(got["win"], 60)
        self.assertEqual(got["channels"][0], "r1c1")
        self.assertIsInstance(got["state"], collections.OrderedDict)
        np.testing.assert_array_equal(got["state"]["f.1.0.weight"], ck["state"]["f.1.0.weight"].arr)
        self.assertEqual(got["state"]["f.0.1.num_batches_tracked"].dtype, np.int64)
        np.testing.assert_array_equal(got["scale_dx"], ck["scale_dx"])

    def test_numpy_network_matches_the_definition(self):
        """BN을 conv에 합치고 행렬 곱으로 계산한 값 = train_nn.CNN을 정의대로 계산한 값."""
        st = cnn_state(3)
        net = tm.SlipNet(tm.read_pt(write_pt(self.d / "m.pt", checkpoint(state=st)))["state"], "m.pt")
        z = np.random.default_rng(1).normal(0, 1, (2, 32, 12)).astype(np.float32)
        got = net.logits(z)
        for b in range(2):
            np.testing.assert_allclose(got[b], naive_logits(st, z[b]), rtol=1e-4, atol=1e-5)

    def test_refuses_code_in_the_pickle_and_runs_nothing(self):
        marker = self.d / "ran"
        cmd = f"touch '{marker}'".encode()
        pkl = b"\x80\x02cos\nsystem\nq\x00X" + len(cmd).to_bytes(4, "little") + cmd + b"\x85R."
        with zipfile.ZipFile(self.d / "evil.pt", "w") as z:
            z.writestr("archive/data.pkl", pkl)
        with self.assertRaises(tm.ModelError) as cm:
            tm.load_slip(self.d / "evil.pt")
        self.assertIn("'os.system'", str(cm.exception))
        self.assertFalse(marker.exists())

    def test_clear_errors_for_wrong_files(self):
        (self.d / "text.pt").write_text("hello")
        (self.d / "old.pt").write_bytes(b"\x80\x02\x8a\x0a" + b"\x00" * 20)
        with zipfile.ZipFile(self.d / "script.pt", "w") as z:
            z.writestr("m/constants.pkl", b"")
            z.writestr("m/code/__torch__.py", "")
        with zipfile.ZipFile(self.d / "other.zip", "w") as z:
            z.writestr("readme.txt", "x")
        bad_shape = cnn_state()
        bad_shape["f.1.0.weight"] = Tensor(np.zeros((64, 32, 3), np.float32))
        cases = {
            "text.pt": "not a PyTorch checkpoint",
            "old.pt": "old torch.save format",
            "script.pt": "TorchScript",
            "other.zip": "no data.pkl",
            write_pt(self.d / "gru.pt", checkpoint(model="gru")).name: "'gru' model",
            write_pt(self.d / "bare.pt", cnn_state()).name: "only network weights",
            write_pt(self.d / "nowin.pt", checkpoint(win=None)).name: "'win' is missing",
            write_pt(self.d / "shape.pt", checkpoint(state=bad_shape)).name: "'f.1.0.weight' has shape (64, 32, 3)",
            write_pt(self.d / "scale.pt", checkpoint(scale_dx=np.zeros(16))).name: "'scale_dx' must be 16 positive",
            write_pt(self.d / "chan.pt", checkpoint(channels=["a"] * 16)).name: "are not r1c1",
            write_pt(self.d / "short.pt", checkpoint(), numel_short=1).name: "points outside its data",
        }
        for name, msg in cases.items():
            with self.subTest(name):
                with self.assertRaises(tm.ModelError) as cm:
                    tm.load_slip(self.d / name)
                self.assertIn(msg, str(cm.exception))
        with self.assertRaisesRegex(tm.ModelError, "File not found"):
            tm.load_slip(self.d / "missing.pt")
        (self.d / "empty").mkdir()
        with self.assertRaisesRegex(tm.ModelError, "No .pt files"):
            tm.load_slip(self.d / "empty")

    def test_folder_is_an_ensemble_and_must_match(self):
        ens = self.d / "ens"
        ens.mkdir()
        write_pt(ens / "a.pt", checkpoint(0))
        write_pt(ens / "b.pt", checkpoint(1))
        det = tm.load_slip(ens)
        self.assertEqual(len(det.nets), 2)
        self.assertEqual(det.name, "ens/ (2 models)")
        self.assertEqual(len(det.meta()["sha256"]), 2)
        write_pt(ens / "c.pt", checkpoint(2, win=40))
        with self.assertRaisesRegex(tm.ModelError, "c.pt differs from a.pt"):
            tm.load_slip(ens)

    def test_detector_waits_for_baseline_and_window(self):
        det = tm.load_slip(write_pt(self.d / "m.pt", checkpoint()))
        rest = 400000 + np.random.default_rng(0).normal(0, 300, (200, 16))
        self.assertIsNone(det.push(rest[0]))                     # baseline 전 (이 프레임도 창에는 들어간다)
        det.set_baseline(rest[:100])
        out = det.push_many(rest[100:])
        self.assertTrue(all(r is None for r in out[:59]))        # 창(60 + 1 프레임)이 찰 때까지
        self.assertEqual(out[59]["state"], "idle")                # head bias가 idle 쪽
        self.assertAlmostEqual(float(np.sum(out[59]["p"])), 1.0, places=5)
        det.restart()
        self.assertIsNone(det.push(rest[0]))


@unittest.skipUnless((REF3 / "Slip_detection_realtime" / "model").is_dir(), "ref 3 파일 없음")
class Ref3SlipTests(unittest.TestCase):
    """받은 ref 3 모델: 배포 앙상블이 torch판과 프레임마다 같고, 다른 모델 파일도 모두 읽힌다."""

    @staticmethod
    def trial(name):
        path = REF3 / "data" / name
        hdr = path.read_text().splitlines()[0].split(",")
        d = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
        order = np.argsort([grid_pos(a, c)[0] * 4 + grid_pos(a, c)[1] for a in ADDRS for c in CHS])
        x = d[:, [hdr.index("b2_%02X_ch%d" % (a, c)) for a in ADDRS for c in CHS]][:, order]   # 모니터 칸 순서
        return d[:, 0], x

    def test_ensemble_matches_torch_frame_by_frame(self):
        ref = np.load(ROOT / "tests" / "data" / "slip_torch_ref.npz")
        names = {0: "idle", 1: "contact", 2: "slip"}
        for k, name in enumerate(ref["trials"]):
            with self.subTest(str(name)):
                t, x = self.trial(str(name))
                det = tm.load_slip(REF3 / "Slip_detection_realtime" / "model")
                det.set_baseline(x[t - t[0] < 1.0])
                p = np.full((len(t), 3), np.nan)
                states, onsets = [], []
                for raw in x:
                    r = det.push(raw)
                    states.append(-1 if r is None else [s for s, v in names.items() if v == r["state"]][0])
                    onsets.append(bool(r and r["onset"]))
                    if r:
                        p[len(states) - 1] = r["p"]
                ok = ~np.isnan(ref[f"P{k}"][:, 0])
                np.testing.assert_array_equal(np.isnan(p[:, 0]), ~ok)
                self.assertLess(float(np.max(np.abs(p[ok] - ref[f"P{k}"][ok]))), 1e-5)
                np.testing.assert_array_equal(states, ref[f"S{k}"])
                np.testing.assert_array_equal(onsets, ref[f"O{k}"])
                # 묶어 넣어도 (GUI는 30 Hz마다 새 프레임을 한 번에) 판정이 같다
                det2 = tm.load_slip(REF3 / "Slip_detection_realtime" / "model")
                det2.set_baseline(x[t - t[0] < 1.0])
                batched = [r for i in range(0, len(x), 4) for r in det2.push_many(x[i:i + 4])]
                self.assertEqual([-1 if r is None else [s for s, v in names.items() if v == r["state"]][0]
                                  for r in batched], list(ref[f"S{k}"]))
        self.assertEqual(int(ref["O0"].sum()), 27)                # slip_pen: slip 경보 27번
        self.assertEqual(int(ref["O1"].sum()), 0)                 # stable_pen: 0번

    def test_every_downloaded_model_loads(self):
        files = sorted(REF3.rglob("*.pt"))
        self.assertGreaterEqual(len(files), 10)
        for f in files:
            with self.subTest(str(f.relative_to(REF3))):
                det = tm.load_slip(f)
                self.assertEqual((det.win, len(det.nets)), (60, 1))
                self.assertAlmostEqual(det.fs, 118.58, places=1)
        det = tm.load_slip(REF3 / "results" / "deploy" / "s0" / "cnn_ampnorm_press_all")
        self.assertEqual(det.name, "model.pt")


def sr_state(arch="espcn", seed=0, **over):
    """tactile_sr 모델과 같은 이름 · 모양의 무작위 가중치 (Tensor). over = {키: 배열}로 바꾸거나 None으로 뺀다."""
    rng = np.random.default_rng(seed)
    st = collections.OrderedDict((k, Tensor(rng.normal(0, 0.05, shape).astype(np.float32)))
                                 for k, shape in tm._sr_specs(arch).items())
    for k, v in over.items():
        if v is None:
            st.pop(k)
        else:
            st[k] = Tensor(v)
    return st


class SuperResTests(unittest.TestCase):
    """초해상 (torch 없이): 합성곱 · PixelShuffle이 정의와 같고, 글리치 제거 · 공중 기준선 따라가기, 파일 검증."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = pathlib.Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_conv_and_pixel_shuffle_follow_the_definition(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0, 1, (2, 3, 4, 5)).astype(np.float32)
        w = rng.normal(0, 1, (4, 3, 3, 3)).astype(np.float32)
        b = rng.normal(0, 1, 4).astype(np.float32)
        got = tm._conv3(x, w.reshape(4, -1), b[:, None])
        xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
        want = np.array([[[[b[o] + np.sum(w[o] * xp[n, :, i:i + 3, j:j + 3]) for j in range(5)] for i in range(4)]
                          for o in range(4)] for n in range(2)])
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)
        y = rng.normal(0, 1, (1, 8, 2, 3))                       # torch PixelShuffle(2): out[c, 2h+i, 2w+j] = in[4c+2i+j, h, w]
        s = tm._shuffle(y)
        self.assertEqual(s.shape, (1, 2, 4, 6))
        for c, i, j, h, ww in ((0, 0, 1, 1, 2), (1, 1, 0, 0, 1), (1, 1, 1, 1, 0)):
            self.assertEqual(s[0, c, 2 * h + i, 2 * ww + j], y[0, 4 * c + 2 * i + j, h, ww])

    def test_streaming_despikes_and_follows_drift_in_the_air(self):
        sr = tm.load_sr(write_pt(self.d / "espcn.pt", sr_state()))
        self.assertEqual((sr.net.arch, sr.arch_name, sr.net.n_params), ("espcn", "ESPCN", 595076 - 64 * 2 - 2))  # tilt 머리 없음
        rng = np.random.default_rng(1)
        rest = 400000 + rng.normal(0, 200, (8, 16))
        sr.set_baseline(rest)
        np.testing.assert_allclose(sr.base, np.median(rest, 0))
        f = 400000 + rng.normal(0, 200, (5, 16))
        f[2, 3] -= 50000                                         # 한 프레임 글리치: 중앙값이 지운다
        out = sr.push_many(f)
        self.assertEqual([r is None for r in out], [True, True, False, False, False])
        np.testing.assert_allclose(out[3]["dC"], np.median(f[1:4], 0) - sr.base)
        self.assertLess(abs(out[3]["dC"][3]), 2000)
        self.assertEqual(out[2]["depth"].shape, (8, 8))
        self.assertTrue(((out[2]["contact"] >= 0) & (out[2]["contact"] <= 1)).all())
        # 공중에서 채널마다 200 counts 떠도 (ΣΔC 3200 < 문턱 4000) 0.3 s가 지나면 기준선이 따라간다 (100 fps)
        sr.set_baseline(400000 + rng.normal(0, 50, (8, 16)))
        self.assertEqual(sr.threshold, max(6 * sr.sigma, 4000.0))
        self.assertEqual(sr.threshold, 4000.0)
        t = np.arange(200) / 100.0
        drift = 400000 + 200 + rng.normal(0, 50, (200, 16))
        res = sr.push_many(drift, t)
        self.assertTrue(res[10]["air"])
        self.assertGreater(res[30]["dC"].mean(), 120)            # 공중 0.3 s가 차기 전엔 옛날 기준선
        self.assertLess(abs(res[40]["dC"].mean()), 60)
        self.assertLess(abs(res[-1]["dC"].mean()), 60)
        self.assertTrue(res[-1]["air"])
        self.assertEqual(sr.n_rezero, 1)
        # 눌린 동안 (ΣΔC가 문턱 위) 과 뗀 뒤 0.3 s는 따라가지 않는다
        press = drift[-1] + 2000                                 # ΣΔC 32 000: 접촉
        first = sr.push_many(np.tile(press, (2, 1)), [2.0, 2.01])
        self.assertEqual([r["air"] for r in first], [True, False])   # 중앙값 때문에 1프레임 늦게 접촉
        base = sr.base.copy()
        sr.push_many(np.tile(press, (98, 1)), 2.02 + np.arange(98) / 100.0)
        np.testing.assert_array_equal(sr.base, base)
        after = sr.push_many(drift[:25], 3.0 + np.arange(25) / 100.0)
        self.assertFalse(any(r["air"] for r in after if r))
        sr.track_air = False                                     # 끄면 영점 그대로 (tactile_sr StreamingSR)
        sr.push_many(drift[:100] + 100, 4.0 + np.arange(100) / 100.0)
        np.testing.assert_array_equal(sr.base, base)
        meta = sr.meta()
        self.assertEqual((meta["arch"], meta["track_air"]), ("espcn", False))
        self.assertEqual(meta["sha256"], tm.file_sha256(self.d / "espcn.pt"))

    def test_taxelformer_weights_load(self):
        sr = tm.load_sr(write_pt(self.d / "tf.pt", sr_state("taxelformer")))
        self.assertEqual((sr.net.arch, sr.net.n_params), ("taxelformer", 775220 - 96 * 96 - 96 - 2 * 96 - 2))  # tilt 머리 없음
        d, c = sr.net.predict(np.zeros((3, 16)))
        self.assertEqual(d.shape, (3, 8, 8))
        self.assertTrue((d >= 0).all())

    def test_clear_errors_for_wrong_files(self):
        cases = {
            write_pt(self.d / "slip.pt", checkpoint()).name: "is a slip detector checkpoint. Load it with 'Slip detector'",
            write_pt(self.d / "other.pt", {"fc.weight": Tensor(np.zeros((2, 2), np.float32))}).name:
                "is not a tactile_sr model",
            write_pt(self.d / "shape.pt", sr_state(**{"up.0.weight": np.zeros((128, 64, 3, 3), np.float32)})).name:
                "'up.0.weight' has shape (128, 64, 3, 3), expected (256, 64, 3, 3) (not the ESPCN of tactile_sr)",
            write_pt(self.d / "miss.pt", sr_state("taxelformer", **{"tf.layers.3.norm2.bias": None})).name:
                "'tf.layers.3.norm2.bias' is missing",
            write_pt(self.d / "nan.pt", sr_state(**{"out.bias": np.array([np.nan, 0], np.float32)})).name:
                "'out.bias' contains NaN",
        }
        for name, msg in cases.items():
            with self.subTest(name):
                with self.assertRaises(tm.ModelError) as cm:
                    tm.load_sr(self.d / name)
                self.assertIn(msg, str(cm.exception))
        with self.assertRaisesRegex(tm.ModelError, "is a folder"):
            tm.load_sr(self.d)
        with self.assertRaisesRegex(tm.ModelError, "tactile super-resolution model"):
            tm.load_slip(write_pt(self.d / "sr.pt", sr_state()))


@unittest.skipUnless((SR / "models" / "espcn_final.pt").exists(), "tactile_sr 파일 없음")
class TactileSRTests(unittest.TestCase):
    """받은 tactile_sr_package: 검증 모델이 보고서 31 값을, 최종 모델이 torch판 결과를 그대로 낸다."""

    @classmethod
    def setUpClass(cls):
        cls.ref = np.load(ROOT / "tests" / "data" / "sr_torch_ref.npz")
        spec = importlib.util.spec_from_file_location("make_sr_reference", ROOT / "tools" / "make_sr_reference.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cls.t, cls.raw = mod.load_log(SR / "examples" / "example_tactile_S3_cross.csv")   # 기준값을 만든 것과 같은 읽기
        cls.t = cls.t - cls.t[0]

    def test_every_downloaded_model_loads(self):
        files = sorted((SR / "models").rglob("*.pt"))
        self.assertEqual(len(files), 8)
        for f in files:
            with self.subTest(f.name):
                sr = tm.load_sr(f)
                self.assertEqual(sr.net.n_params, 595076 if sr.net.arch == "espcn" else 775220)   # model_card.json
                self.assertEqual(sr.net.arch, "espcn" if f.name.startswith("espcn") else "taxelformer")

    def test_validation_models_reproduce_report31(self):
        """tests/check_package.py 2번과 같은 검사: 검증용 LOSO 모델 6개가 보고서 31 표본 27개 × 64칸을 1 µm 안으로."""
        S = json.loads((SR / "examples" / "report31_samples.json").read_text(encoding="utf-8"))["samples"]
        X = np.array([s["dC_counts"] for s in S])
        for tag, key in (("espcn", "report31_espcn_loso_depth_mm"), ("tf", "report31_tf_loso_depth_mm")):
            for shape in ("single", "cross", "stair"):
                with self.subTest(f"{tag} {shape}"):
                    idx = [i for i, s in enumerate(S) if s["shape"] == shape]
                    depth, _ = tm.load_sr(SR / "models" / "validated_loso" / f"{tag}_loso_{shape}.pt").net.predict(X[idx])
                    want = np.array([S[i][key] for i in idx]).reshape(-1, 8, 8)
                    self.assertLess(float(np.abs(depth - want).max()), 1e-3)

    def test_final_models_match_torch(self):
        X = self.ref["r31_X"]
        for arch in ("espcn", "taxelformer"):
            with self.subTest(arch):
                depth, contact = tm.load_sr(SR / "models" / f"{arch}_final.pt").net.predict(X)
                self.assertLess(float(np.abs(depth - self.ref[f"r31_{arch}_depth"]).max()), 1e-4)   # 0.1 µm
                self.assertLess(float(np.abs(contact - self.ref[f"r31_{arch}_contact"]).max()), 1e-4)

    def test_streaming_matches_torch_on_the_example_log(self):
        """예제 로그 (십자 압자 9회, 11 013 프레임)를 기준선 고정 · 글리치 제거로 한 프레임씩: StreamingSR과 같다."""
        self.assertEqual(len(self.t), int(self.ref["log_n"]))
        np.testing.assert_allclose(self.raw.sum(0), self.ref["log_raw_sum"])
        for arch, n in (("espcn", len(self.t)), ("taxelformer", 3000)):
            with self.subTest(arch):
                sr = tm.load_sr(SR / "models" / f"{arch}_final.pt")
                sr.track_air = False
                sr.set_baseline(self.raw[:8])
                out = [r for i in range(0, n, 4) for r in sr.push_many(self.raw[i:i + 4])]   # 30 Hz 묶음처럼
                self.assertEqual([r is None for r in out[:3]], [True, True, False])
                dmax = np.array([np.nan if r is None else r["depth"].max() for r in out])
                ok = ~np.isnan(self.ref[f"st_{arch}_maxdepth"][:n])
                self.assertLess(float(np.abs(dmax[ok] - self.ref[f"st_{arch}_maxdepth"][:n][ok]).max()), 1e-4)
                cells = np.array([-1 if r is None else int((r["contact"] > 0.5).sum()) for r in out])
                self.assertGreater(float(np.mean(cells == self.ref[f"st_{arch}_ncells"][:n])), 0.9995)
                if arch == "espcn":
                    idx = self.ref["st_idx"]
                    np.testing.assert_allclose(np.stack([out[i]["depth"] for i in idx]), self.ref["st_espcn_depth"],
                                               atol=1e-4)
                    self.assertEqual(int(self.ref["st_espcn_ncells"].max()), 16)      # 가장 깊이 누를 때 16칸

    def test_follow_drift_removes_false_contact(self):
        """기준선 고정이면 공중 프레임의 절반 넘게 '믿을 만한 접촉'(드리프트), 공중에서 따라가면 패키지 오프라인 가까이."""
        air, off_rel = self.ref["off_air"], self.ref["off_reliable"]
        rel = lambda dmax, n: (n > 0) & (dmax >= tm.SR_RELIABLE_MM)
        fixed = rel(self.ref["st_espcn_maxdepth"], self.ref["st_espcn_ncells"])[2:]
        sr = tm.load_sr(SR / "models" / "espcn_final.pt")
        sr.set_baseline(self.raw[:8])
        out = [r for i in range(0, len(self.t), 4) for r in sr.push_many(self.raw[i:i + 4], self.t[i:i + 4])]
        tracked = np.array([tm.sr_summary(r["depth"], r["contact"])["reliable"] for r in out[2:]])
        a, o = air[1:-1], off_rel[1:-1]                          # 결과 i = 가운데(i − 1) 프레임
        self.assertGreater(fixed[a].mean(), 0.5)
        self.assertLess(tracked[a].mean(), 0.03)
        self.assertLess(o[a].mean(), 0.01)                       # 오프라인 (앞뒤를 다 보는) 자동 기준선
        self.assertGreater(tracked[~a].mean(), 0.9)              # 실제로 누른 동안은 그대로 접촉
        self.assertGreater(np.mean(tracked == o), 0.97)
        self.assertEqual(sr.n_rezero, 10)                        # 누름 9회 사이 · 앞뒤 공중 구간


if __name__ == "__main__":
    unittest.main()
