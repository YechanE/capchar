"""촉각 센서 모델 불러오기: 정전용량 → 힘 (Cap2Force, ref 2)과 slip 판정기 (1D CNN, ref 3). Qt를 쓰지 않는다.

힘 모델 (ref2. Cap2Force): 채널마다 F = a·Δ³ + b·Δ² + c·Δ [N], Δ = 그 채널의 정전용량 변화 [pF].
    CSV 열 channel, a_N_per_pF3, b_N_per_pF2, c_N_per_pF (261022 calibration_coefficients.csv, 261029 sum16_coefficients.csv).
    channel = GW_Tactile Monitor 이름 T<보드>_r<행>c<열>_diff (모니터 히트맵 칸, r0c0 = 왼쪽 위).
    Δ = (raw − 영점) × 2.1 / 2²⁰ pF/count (ref 2 fit 스크립트의 CAP_PER_COUNT). 가짜 Cap(pF)은 값이 이미 pF다.
    Σ F = 누르는 힘 전체는 sum16 모델(261029)의 뜻이다. 단일 탁셀 교정(261022)을 여러 탁셀에 걸쳐 더하면
    26–39 % 크게 나온다 (ref 2 README). 그 파일은 single_taxel로 표시한다.
slip 판정기 (ref3. slip detection): train_nn.py가 저장한 model.pt (CNN, 0.5 s 창). 파일 하나, 또는 폴더 안 .pt 전부를
    앙상블(확률 평균)로 쓴다. 전처리 · 판정 규칙은 Slip_detection_realtime/slipnet.SlipDetector와 같다
    (thr 0.9, k 3 프레임, holdoff 0.15 s, idle 동안 baseline을 시정수 20 s로 따라감, 0.5 s 안에 다시 켜지면 같은 slip).
    .pt는 torch 없이 읽는다. zip 속 data.pkl을 허용한 이름(텐서 · numpy 배열 · 기본 값)만 푸는 unpickler로 읽으므로
    파일에 든 코드는 실행되지 않고, 다른 이름을 부르는 파일은 거절한다. 신경망 계산도 numpy로 한다 (BatchNorm은 합쳐 둠).
초해상 (tactile_sr_package, 4×4 → 8×8): ESPCN 또는 TaxelFormer의 state_dict (.pt). 탁셀 16개 ΔC [counts] →
    2.75 mm 칸 8×8의 압입 깊이 [mm]와 접촉 확률 (0.5 초과 = 접촉 칸). 칸 (i, j) = 모니터 칸 (i // 2, j // 2)의 2×2 조각.
    전처리는 패키지의 StreamingSR과 같다: 채널별 3-프레임 중앙값(글리치 제거, 1프레임 늦음) − 기준선(영점 프레임의 중앙값),
    모델 입력 = ΔC / 1e4. 신경망(tactile_sr/models.py)은 numpy로 옮겼다. '믿을 만한 접촉' = 최대 깊이 ≥ 0.1 mm.
입력 순서: 세 모델 모두 모니터 칸 순서 (r0c0, r0c1, …, r3c3 = slipnet의 r1c1 … r4c4).
    CapChar 탁셀 순서(탁셀 1 … 16)에서 바꾸는 표는 monitor_order(cells).
"""

from __future__ import annotations

import codecs
import collections
import csv
import hashlib
import io
import math
import pathlib
import pickle
import re
import zipfile
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.special import erf

try:
    from numpy._core import multiarray as _np_ma
except ImportError:                    # numpy < 2
    from numpy.core import multiarray as _np_ma

COUNTS_TO_PF = 2.1 / 2 ** 20          # pF/count (ref 2 fit_cap_force.py · fit_sum16_model.py)
FORCE_COLS = ("a_N_per_pF3", "b_N_per_pF2", "c_N_per_pF")
CHAN_RE = re.compile(r"^T(\d)_r([0-3])c([0-3])_diff$")
MAX_CSV_BYTES = 1 << 20
MAX_PT_BYTES = 64 << 20               # 압축을 푼 크기 합 (배포 모델은 약 0.15 MB)
MAX_ENSEMBLE = 16
IDLE, STABLE, SLIP = 0, 1, 2
CNN_LAYERS = ((32, 32, 1), (32, 64, 2), (64, 64, 4))   # (입력, 출력, dilation), kernel 5 (train_nn.CNN)
KERNEL = 5
BN_EPS = 1e-5
SR_SCALE = 1e4                         # 초해상 모델 입력 = ΔC [counts] / 1e4 (tactile_sr geometry.SCALE_X)
SR_PIX = 2.75                          # 출력 칸 [mm]
SR_RELIABLE_MM = 0.1                   # 믿을 만한 접촉: 최대 깊이 ≥ 0.1 mm (tactile_sr summarize)
LN_EPS = 1e-5


class ModelError(ValueError):
    """모델 파일을 쓸 수 없다. 메시지는 GUI에 그대로 보인다 (영어)."""


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def monitor_order(cells) -> np.ndarray:
    """CapChar 탁셀 순서 값 v → 모니터 칸 순서는 v[idx]. cells = 탁셀마다 (모니터 r, c, 칩, 채널); 없으면 그대로."""
    cells = [tuple(c) for c in (cells or []) if c]
    if len(cells) != 16:
        return np.arange(16)
    idx = np.full(16, -1)
    for k, (r, c, *_) in enumerate(cells):
        idx[int(r) * 4 + int(c)] = k
    return idx if (idx >= 0).all() else np.arange(16)


# ── 힘 모델 (Cap2Force) ─────────────────────────────────────────────
class ForceModel:
    """칸마다 3차식. coef = (16, 3) 모니터 칸 순서 (a, b, c)."""

    def __init__(self, path, coef: np.ndarray, board: int, single_taxel: bool, sha256: str):
        self.path = str(path)
        self.coef = np.asarray(coef, float)
        self.board = board
        self.single_taxel = single_taxel
        self.sha256 = sha256

    @property
    def name(self) -> str:
        return pathlib.Path(self.path).name

    def forces(self, dcap_pF) -> np.ndarray:
        """Δ [pF] (…, 16, 모니터 칸 순서) → 칸마다 힘 [N]."""
        s = np.asarray(dcap_pF, float)
        a, b, c = self.coef[:, 0], self.coef[:, 1], self.coef[:, 2]
        return ((a * s + b) * s + c) * s

    def total(self, dcap_pF) -> np.ndarray:
        return np.nansum(self.forces(dcap_pF), axis=-1)

    def meta(self) -> dict:
        return {"kind": "cap2force cubic", "file": self.path, "sha256": self.sha256, "board": f"T{self.board}",
                "fit": "single-taxel (sum over several taxels overestimates)" if self.single_taxel
                       else "16-channel sum",
                "formula": "F = a*d^3 + b*d^2 + c*d per channel, total = sum of 16; d = (raw - zero) * 2.1/2^20 pF "
                           "(simulated sensor: value already in pF); zero = Taxels window zero",
                "coefficients": {f"T{self.board}_r{m // 4}c{m % 4}_diff": [float(x) for x in self.coef[m]]
                                 for m in range(16)}}


def load_force_csv(path) -> ForceModel:
    """Cap2Force 계수 CSV를 읽는다. 열 · 채널 이름 · 값을 확인하고, 틀리면 ModelError."""
    p = pathlib.Path(path)
    if not p.is_file():
        raise ModelError(f"File not found: {p}")
    if p.stat().st_size > MAX_CSV_BYTES:
        raise ModelError(f"{p.name} is {p.stat().st_size // 1024} KB; a coefficient file is about 1 KB")
    try:
        text = p.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ModelError(f"{p.name} is not a text CSV file") from None
    rows = list(csv.DictReader(io.StringIO(text)))
    cols = [c.strip() for c in (csv.DictReader(io.StringIO(text)).fieldnames or [])]
    need = ("channel",) + FORCE_COLS
    miss = [c for c in need if c not in cols]
    if miss:
        raise ModelError(f"Not a Cap2Force coefficient file: missing column(s) {', '.join(miss)}. "
                         f"Expected columns: {', '.join(need)} (ref 2 calibration_coefficients.csv or "
                         "sum16_coefficients.csv)")
    coef = np.full((16, 3), np.nan)
    boards = set()
    for i, row in enumerate(rows, start=2):
        row = {(k or "").strip(): (v or "").strip() for k, v in row.items()}
        name = row["channel"]
        if not name:
            continue
        m = CHAN_RE.match(name)
        if not m:
            raise ModelError(f"Line {i}: channel '{name}' is not a GW_Tactile Monitor name like T1_r0c0_diff")
        boards.add(int(m.group(1)))
        k = int(m.group(2)) * 4 + int(m.group(3))
        if not np.isnan(coef[k, 0]):
            raise ModelError(f"Line {i}: channel {name} appears twice")
        try:
            vals = [float(row[c]) for c in FORCE_COLS]
        except ValueError:
            raise ModelError(f"Line {i}: coefficients of {name} are not numbers") from None
        if not all(math.isfinite(v) for v in vals):
            raise ModelError(f"Line {i}: coefficients of {name} are not finite")
        coef[k] = vals
    if len(boards) > 1:
        raise ModelError(f"Channels from more than one board ({', '.join(f'T{b}' for b in sorted(boards))})")
    missing = [f"r{k // 4}c{k % 4}" for k in range(16) if np.isnan(coef[k, 0])]
    if missing:
        raise ModelError(f"Coefficients missing for {len(missing)} of 16 taxels: {', '.join(missing)}")
    single = "n_samples" in cols or "rmse_N" in cols            # 261022 fit_cap_force.py (탁셀 하나씩 누른 교정)
    return ForceModel(p.resolve(), coef, boards.pop(), single, file_sha256(p))


# ── .pt 읽기 (torch 없이) ────────────────────────────────────────────
class _Storage:
    """torch FloatStorage 같은 이름 대신 쓰는 표시 (numpy dtype만 담는다)."""

    def __init__(self, name: str, dtype):
        self.name, self.dtype = name, np.dtype(dtype)


_STORAGES = {n: _Storage(n, d) for n, d in (
    ("FloatStorage", "<f4"), ("DoubleStorage", "<f8"), ("HalfStorage", "<f2"), ("LongStorage", "<i8"),
    ("IntStorage", "<i4"), ("ShortStorage", "<i2"), ("CharStorage", "i1"), ("ByteStorage", "u1"),
    ("BoolStorage", "?"))}


def _rebuild_tensor(storage, offset, size, stride, requires_grad=False, hooks=None, metadata=None):
    if not isinstance(storage, np.ndarray):
        raise ModelError("Tensor without data in the checkpoint")
    size, stride = tuple(int(x) for x in size), tuple(int(x) for x in stride)
    if len(size) != len(stride) or offset < 0 or any(x < 0 for x in size + stride):
        raise ModelError("Malformed tensor in the checkpoint")
    if 0 in size:
        return np.zeros(size, storage.dtype)
    last = int(offset) + sum((n - 1) * s for n, s in zip(size, stride))
    if last >= len(storage):
        raise ModelError("Tensor points outside its data in the checkpoint")
    return np.lib.stride_tricks.as_strided(storage[int(offset):], size,
                                           [s * storage.itemsize for s in stride]).copy()


def _encode(text, encoding="latin1"):
    if encoding not in ("latin1", "latin-1") or not isinstance(text, str):
        raise ModelError("Unexpected byte encoding in the checkpoint")
    return codecs.encode(text, "latin1")


_SAFE = {
    ("collections", "OrderedDict"): collections.OrderedDict,
    ("torch._utils", "_rebuild_tensor_v2"): _rebuild_tensor,
    ("torch._utils", "_rebuild_parameter"): lambda data, requires_grad=False, hooks=None: data,
    ("numpy", "ndarray"): np.ndarray,
    ("numpy", "dtype"): np.dtype,
    ("numpy._core.multiarray", "_reconstruct"): _np_ma._reconstruct,
    ("numpy.core.multiarray", "_reconstruct"): _np_ma._reconstruct,
    ("numpy._core.multiarray", "scalar"): _np_ma.scalar,
    ("numpy.core.multiarray", "scalar"): _np_ma.scalar,
    ("_codecs", "encode"): _encode,
    **{("torch", n): s for n, s in _STORAGES.items()},
}


class _Unpickler(pickle.Unpickler):
    """허용한 이름만 푼다. 그 밖의 이름(os.system 등)은 부르기 전에 ModelError."""

    def __init__(self, data: bytes, zf: zipfile.ZipFile, prefix: str):
        super().__init__(io.BytesIO(data))
        self.zf, self.prefix = zf, prefix
        self._cache: Dict[str, np.ndarray] = {}

    def find_class(self, module, name):
        f = _SAFE.get((module, name))
        if f is None:
            raise ModelError(f"Refused to load: the file asks for '{module}.{name}'. Only tensors, numpy arrays and "
                             "plain values are allowed (nothing in the file is executed)")
        return f

    def persistent_load(self, pid):
        if not (isinstance(pid, tuple) and len(pid) == 5 and pid[0] == "storage" and isinstance(pid[1], _Storage)):
            raise ModelError("Unsupported tensor storage in the checkpoint")
        key = str(pid[2])
        if key not in self._cache:
            try:
                raw = self.zf.read(f"{self.prefix}/data/{key}")
            except KeyError:
                raise ModelError(f"Tensor data {key} is missing from the checkpoint") from None
            n = len(raw) // pid[1].dtype.itemsize
            self._cache[key] = np.frombuffer(raw[:n * pid[1].dtype.itemsize], pid[1].dtype)
        arr = self._cache[key]
        if arr.dtype != pid[1].dtype:
            raise ModelError("One tensor storage is used with two types in the checkpoint")
        return arr


def read_pt(path):
    """torch.save (zip, PyTorch ≥ 1.6) 파일을 numpy로 읽는다. 텐서 = np.ndarray."""
    p = pathlib.Path(path)
    if not p.is_file():
        raise ModelError(f"File not found: {p}")
    if not zipfile.is_zipfile(p):
        head = p.read_bytes()[:2]
        if head[:1] == b"\x80":
            raise ModelError(f"{p.name} uses the old torch.save format (before PyTorch 1.6), which is not supported")
        raise ModelError(f"{p.name} is not a PyTorch checkpoint (.pt zip file)")
    with zipfile.ZipFile(p) as zf:
        infos = zf.infolist()
        if sum(i.file_size for i in infos) > MAX_PT_BYTES:
            raise ModelError(f"{p.name} is larger than {MAX_PT_BYTES >> 20} MB unpacked; a slip model is about 0.15 MB")
        names = [i.filename for i in infos]
        pkl = [n for n in names if n.endswith("/data.pkl") and n.count("/") == 1]
        if not pkl:
            if any(n.endswith("/constants.pkl") or "/code/" in n for n in names):
                raise ModelError(f"{p.name} is a TorchScript model (torch.jit.save). Use the checkpoint that "
                                 "train_nn.py saves (model.pt)")
            raise ModelError(f"{p.name} is a zip file but not a PyTorch checkpoint (no data.pkl)")
        prefix = pkl[0].split("/")[0]
        order = zf.read(f"{prefix}/byteorder").strip() if f"{prefix}/byteorder" in names else b"little"
        if order != b"little":
            raise ModelError(f"{p.name} was saved on a big-endian machine; not supported")
        try:
            return _Unpickler(zf.read(pkl[0]), zf, prefix).load()
        except ModelError:
            raise
        except Exception as e:
            raise ModelError(f"{p.name}: the checkpoint could not be read ({type(e).__name__}: {e})") from None


# ── slip 판정기 ──────────────────────────────────────────────────────
class SlipNet:
    """train_nn.CNN (eval): conv(k5, dilation 1/2/4) + BatchNorm + ReLU 세 번 → 시간 평균 → Linear. BN은 conv에 합쳐 둔다."""

    def __init__(self, state: dict, name: str = ""):
        def get(key, shape):
            v = state.get(key)
            if not isinstance(v, np.ndarray):
                raise ModelError(f"{name}: '{key}' is missing from the network weights")
            if v.shape != shape:
                raise ModelError(f"{name}: '{key}' has shape {tuple(v.shape)}, expected {shape} "
                                 "(not the CNN of train_nn.py)")
            if not np.isfinite(v).all():
                raise ModelError(f"{name}: '{key}' contains NaN or infinity")
            return v.astype(np.float64)

        self.layers = []
        for i, (cin, cout, d) in enumerate(CNN_LAYERS):
            w = get(f"f.{i}.0.weight", (cout, cin, KERNEL))
            b = get(f"f.{i}.0.bias", (cout,))
            g, beta = get(f"f.{i}.1.weight", (cout,)), get(f"f.{i}.1.bias", (cout,))
            mean, var = get(f"f.{i}.1.running_mean", (cout,)), get(f"f.{i}.1.running_var", (cout,))
            s = g / np.sqrt(var + BN_EPS)
            self.layers.append(((w * s[:, None, None]).reshape(cout, cin * KERNEL).astype(np.float32),
                                ((b - mean) * s + beta).astype(np.float32)[:, None], d))
        self.hw = get("head.1.weight", (3, CNN_LAYERS[-1][1])).astype(np.float32)
        self.hb = get("head.1.bias", (3,)).astype(np.float32)

    def logits(self, z: np.ndarray) -> np.ndarray:
        """z (B, 32, win) float32 → (B, 3)."""
        h = z
        for w, b, d in self.layers:
            n, c, length = h.shape
            hp = np.pad(h, ((0, 0), (0, 0), (2 * d, 2 * d)))
            cols = np.stack([hp[:, :, j * d:j * d + length] for j in range(KERNEL)], axis=2)
            h = np.maximum(w @ cols.reshape(n, c * KERNEL, length) + b, 0.0)
        return h.mean(-1) @ self.hw.T + self.hb


def _softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


class SlipDetector:
    """프레임(16칸, 모니터 칸 순서 raw)을 하나씩 넣으면 상태를 돌려준다. slipnet.SlipDetector의 numpy판.

      det = load_slip("model/")              # .pt 하나 또는 폴더 (앙상블)
      det.set_baseline(frames)               # 아무것도 닿지 않은 raw 프레임들 (N, 16)
      r = det.push(raw16)                    # 창이 차기 전엔 None
      r["state"] "idle" | "contact" | "slip",  r["onset"] 새 slip,  r["p"] [P(idle), P(stable), P(slip)],
      r["t_contact"] 접촉 시작 후 경과 [s]
    """

    def __init__(self, nets: List[SlipNet], win: int, amp_norm: bool, scale_dx, scale_dd, fs: float,
                 paths: Sequence[str] = (), thr: float = 0.9, k: int = 3, holdoff: float = 0.15,
                 base_tau: float = 20.0, rearm: float = 0.5):
        self.nets, self.win, self.amp = nets, int(win), bool(amp_norm)
        self.sdx = np.asarray(scale_dx, np.float64)
        self.sdd = np.asarray(scale_dd, np.float64)
        self.fs = float(fs)
        self.paths = [str(p) for p in paths]
        self.thr, self.k, self.holdoff, self.base_tau, self.rearm = thr, k, holdoff, base_tau, rearm
        self.hold_n = int(round(holdoff * self.fs))
        self.alpha = 1.0 / (base_tau * self.fs) if base_tau > 0 else 0.0
        self.rearm_n = int(round(rearm * self.fs))
        self.base: Optional[np.ndarray] = None
        self.sha256: List[str] = []
        self.restart()

    def restart(self):
        """창을 비우고 처음부터 (프레임이 끊겼을 때). baseline은 그대로."""
        self.buf = np.zeros((self.win + 1, 16))
        self.n = 0
        self.last_alarm = -10 ** 9
        self._reset_decision()

    def _reset_decision(self):
        self.t_on = None
        self.run = 0
        self.alarm = False
        self.idle_run = 0

    def set_baseline(self, frames) -> float:
        """정지 레벨 = 중앙값. 반환: 그 구간의 최대 |Δ| / scale (1을 넘으면 그동안 뭔가 닿았을 수 있음)."""
        x = np.asarray(frames, np.float64).reshape(-1, 16)
        self.base = np.median(x, 0)
        self._reset_decision()
        return float(np.max(np.abs(x - self.base) / self.sdx))

    def _probs(self, windows: np.ndarray) -> np.ndarray:
        """windows (B, win+1, 16) raw → (B, 3) 앙상블 확률."""
        dx = windows - self.base
        a = dx[:, 1:] / self.sdx
        d = np.diff(dx, axis=1) / self.sdd
        z = np.concatenate([a, d], 2).transpose(0, 2, 1).astype(np.float32)
        if self.amp:
            z = z / np.maximum(np.abs(z[:, :16]).max(axis=(1, 2), keepdims=True), np.float32(1.0))
        return np.mean([_softmax(net.logits(z)) for net in self.nets], axis=0)

    def push(self, raw) -> Optional[dict]:
        return self.push_many([raw])[0]

    def push_many(self, frames) -> List[Optional[dict]]:
        """여러 프레임을 차례로 넣는다. 신경망은 한 번에 계산하고 (baseline은 묶음 시작 값), 판정은 프레임마다."""
        frames = np.asarray(frames, np.float64).reshape(-1, 16)
        out: List[Optional[dict]] = [None] * len(frames)
        wins, at = [], []
        for i, x in enumerate(frames):
            self.buf[:-1] = self.buf[1:]
            self.buf[-1] = x
            self.n += 1
            if self.base is not None and self.n >= self.win + 1:
                wins.append(self.buf.copy())
                at.append((i, self.n))
        if not wins:
            return out
        P = self._probs(np.stack(wins))
        for (i, n), p, w in zip(at, P, wins):
            out[i] = self._decide(p, n, w)
        return out

    def _decide(self, p, n, w) -> dict:
        prev = self.alarm
        if p.argmax() == IDLE:
            self.t_on, self.run, self.alarm = None, 0, False
            self.idle_run += 1
            a_last = (w[-1] - self.base) / self.sdx
            if self.alpha and self.idle_run >= self.win and np.all(np.abs(a_last) < 1.0):
                self.base = self.base + self.alpha * (w[-1] - self.base)
        else:
            self.idle_run = 0
            if self.t_on is None:
                self.t_on = n
            self.run = self.run + 1 if p[SLIP] >= self.thr else 0
            self.alarm = self.run >= self.k and n - self.t_on >= self.hold_n
        state = "slip" if self.alarm else ("idle" if self.t_on is None else "contact")
        onset = self.alarm and not prev and n - self.last_alarm > self.rearm_n
        if self.alarm:
            self.last_alarm = n
        return dict(p=p, state=state, onset=bool(onset),
                    t_contact=0.0 if self.t_on is None else (n - self.t_on) / self.fs)

    @property
    def name(self) -> str:
        if len(self.paths) == 1:
            return pathlib.Path(self.paths[0]).name
        return f"{pathlib.Path(self.paths[0]).parent.name}/ ({len(self.paths)} models)"

    def meta(self) -> dict:
        return {"kind": "slip CNN" + (" ensemble" if len(self.paths) > 1 else ""),
                "files": self.paths, "sha256": self.sha256, "win": self.win, "fs_hz": round(self.fs, 3),
                "amp_norm": self.amp, "thr": self.thr, "k": self.k, "holdoff_s": self.holdoff,
                "base_tau_s": self.base_tau, "rearm_s": self.rearm,
                "input": "raw in monitor cell order r0c0..r3c3, baseline = Taxels window zero",
                "note": "shown live in the Taxels window only; cap.csv keeps the raw values"}


def _checkpoint(path) -> dict:
    name = pathlib.Path(path).name
    ck = read_pt(path)
    if not isinstance(ck, dict):
        raise ModelError(f"{name} does not hold a checkpoint dict")
    if "state" not in ck:
        if "inp.weight" in ck or "emb.0.weight" in ck:
            raise ModelError(f"{name} is a tactile super-resolution model (tactile_sr). Load it with "
                             "'Super-resolution 8×8'")
        if any(str(k).startswith("f.0.") for k in ck):
            raise ModelError(f"{name} holds only network weights. The slip detector also needs win, scale_dx and "
                             "scale_dd: use the model.pt that train_nn.py saves")
        raise ModelError(f"{name} is not a slip-detection checkpoint from train_nn.py (no 'state')")
    kind = ck.get("model", "cnn")
    if kind != "cnn":
        raise ModelError(f"{name} is a '{kind}' model. Only the CNN models (as used by Slip_detection_realtime) "
                         "are supported")
    for key in ("win", "scale_dx", "scale_dd", "amp_norm"):
        if key not in ck:
            raise ModelError(f"{name}: '{key}' is missing from the checkpoint")
    try:
        win = int(ck["win"])
        sdx = np.asarray(ck["scale_dx"], float).reshape(-1)
        sdd = np.asarray(ck["scale_dd"], float).reshape(-1)
        fs = float(ck.get("fs", 119.0))
    except (TypeError, ValueError):
        raise ModelError(f"{name}: win / scale_dx / scale_dd / fs have the wrong type") from None
    if not 8 <= win <= 4096:
        raise ModelError(f"{name}: window of {win} frames is out of range")
    for key, v in (("scale_dx", sdx), ("scale_dd", sdd)):
        if v.shape != (16,) or not np.isfinite(v).all() or (v <= 0).any():
            raise ModelError(f"{name}: '{key}' must be 16 positive numbers")
    if not (math.isfinite(fs) and 1.0 <= fs <= 10000.0):
        raise ModelError(f"{name}: frame rate fs = {fs} Hz is out of range")
    chans = ck.get("channels")
    want = [f"r{r}c{c}" for r in range(1, 5) for c in range(1, 5)]
    if chans is not None and list(chans) != want:
        raise ModelError(f"{name}: channels {list(chans)[:4]}… are not r1c1 … r4c4 in row order")
    state = ck["state"]
    if not isinstance(state, dict):
        raise ModelError(f"{name}: 'state' is not a dict of weights")
    return dict(net=SlipNet(state, name), win=win, sdx=sdx, sdd=sdd, fs=fs, amp=bool(ck["amp_norm"]))


def load_slip(path, **kw) -> SlipDetector:
    """slip 판정기: .pt 파일 하나, 또는 .pt가 든 폴더 (전부 앙상블). kw = thr, k, holdoff, base_tau, rearm."""
    p = pathlib.Path(path)
    if p.is_dir():
        paths = sorted(p.glob("*.pt"))
        if not paths:
            raise ModelError(f"No .pt files in {p}")
        if len(paths) > MAX_ENSEMBLE:
            raise ModelError(f"{len(paths)} .pt files in {p.name}; at most {MAX_ENSEMBLE} in one ensemble")
    elif p.is_file():
        paths = [p]
    else:
        raise ModelError(f"File not found: {p}")
    cks = [_checkpoint(x) for x in paths]
    c0 = cks[0]
    for x, c in zip(paths[1:], cks[1:]):
        if (c["win"] != c0["win"] or c["amp"] != c0["amp"] or not np.allclose(c["sdx"], c0["sdx"])
                or not np.allclose(c["sdd"], c0["sdd"]) or not math.isclose(c["fs"], c0["fs"], rel_tol=0.02)):
            raise ModelError(f"Ensemble models must share window, scales and frame rate (same training trials): "
                             f"{x.name} differs from {paths[0].name}")
    det = SlipDetector([c["net"] for c in cks], c0["win"], c0["amp"], c0["sdx"], c0["sdd"], c0["fs"],
                       paths=[str(x.resolve()) for x in paths], **kw)
    det.sha256 = [file_sha256(x) for x in paths]
    return det


# ── 초해상 (tactile_sr, 4×4 → 8×8) ──────────────────────────────────
def _gelu(x):
    return 0.5 * x * (1.0 + erf(x / np.float32(math.sqrt(2.0))))


def _conv3(x, w, b):
    """3×3 합성곱, padding 1. x (B, C, H, W), w (O, C·9), b (O, 1)."""
    n, c, h, wd = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    cols = np.stack([xp[:, :, i:i + h, j:j + wd] for i in range(3) for j in range(3)], axis=2)
    return (w @ cols.reshape(n, c * 9, h * wd) + b).reshape(n, -1, h, wd)


def _shuffle(x, s: int = 2):
    """PixelShuffle: (B, C·s², H, W) → (B, C, H·s, W·s)."""
    n, c, h, w = x.shape
    return x.reshape(n, c // (s * s), s, s, h, w).transpose(0, 1, 4, 2, 5, 3).reshape(n, c // (s * s), h * s, w * s)


def _layer_norm(x, g, b):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + np.float32(LN_EPS)) * g + b


def _sr_feat(x):
    """(B, 16) [1e4 counts] → (B, 16, 3) 동적 범위 압축 특징 (models.feat)."""
    s = np.sign(x)
    return np.stack([x / np.float32(10.0), s * np.log1p(np.abs(x)), s * np.sqrt(np.abs(x) + np.float32(1e-6)) / 3], -1)


def _sr_coords(n_batch: int, n: int = 4):
    c = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    v, u = np.meshgrid(c, c, indexing="ij")
    return np.broadcast_to(np.stack([u, v])[None], (n_batch, 2, n, n))


# 구조 = tactile_sr/models.py의 기본값. TaxelFormer의 head 수(4)는 가중치로 알 수 없어 정해 둔다.
ESPCN_C, ESPCN_LR, ESPCN_HR = 64, 4, 2
TF_D, TF_LAYERS, TF_HEADS, TF_FF, TF_C, TF_HR = 96, 4, 4, 192, 64, 3


def _sr_specs(arch: str) -> Dict[str, tuple]:
    conv = lambda o, i, k=3: {"weight": (o, i, k, k), "bias": (o,)}
    res = lambda pre, c, ca: {**{f"{pre}.b.{j}.{p}": s for j in (0, 2) for p, s in conv(c, c).items()},
                              **({f"{pre}.ca.1.{p}": s for p, s in conv(c // 4, c, 1).items()} |
                                 {f"{pre}.ca.3.{p}": s for p, s in conv(c, c // 4, 1).items()} if ca else {})}
    if arch == "espcn":
        c = ESPCN_C
        spec = {f"inp.{p}": s for p, s in conv(c, 5).items()}
        for i in range(ESPCN_LR):
            spec.update(res(f"lr.{i}", c, False))
        spec.update({f"up.0.{p}": s for p, s in conv(4 * c, c).items()})
        for i in range(ESPCN_HR):
            spec.update(res(f"hr.{i}", c, False))
        spec.update({f"out.{p}": s for p, s in conv(2, c).items()})
        return spec
    d, c = TF_D, TF_C
    spec = {"pos": (1, 16, d), "emb.0.weight": (d, 3), "emb.0.bias": (d,), "emb.2.weight": (d, d), "emb.2.bias": (d,),
            "norm.weight": (d,), "norm.bias": (d,)}
    for i in range(TF_LAYERS):
        L = f"tf.layers.{i}"
        spec.update({f"{L}.self_attn.in_proj_weight": (3 * d, d), f"{L}.self_attn.in_proj_bias": (3 * d,),
                     f"{L}.self_attn.out_proj.weight": (d, d), f"{L}.self_attn.out_proj.bias": (d,),
                     f"{L}.linear1.weight": (TF_FF, d), f"{L}.linear1.bias": (TF_FF,),
                     f"{L}.linear2.weight": (d, TF_FF), f"{L}.linear2.bias": (d,),
                     f"{L}.norm1.weight": (d,), f"{L}.norm1.bias": (d,), f"{L}.norm2.weight": (d,), f"{L}.norm2.bias": (d,)})
    spec.update({f"to_map.{p}": s for p, s in conv(4 * c, d + 2).items()})
    for i in range(TF_HR):
        spec.update(res(f"hr.{i}", c, True))
    spec.update({f"out.{p}": s for p, s in conv(2, c).items()})
    return spec


class SRNet:
    """tactile_sr/models.py의 ESPCN · TaxelFormer (eval)를 numpy로. predict(ΔC counts) → 깊이 [mm], 접촉 확률."""

    def __init__(self, state: dict, name: str = ""):
        if "inp.weight" in state:
            self.arch = "espcn"
        elif "emb.0.weight" in state:
            self.arch = "taxelformer"
        else:
            raise ModelError(f"{name} is not a tactile_sr model (ESPCN or TaxelFormer weights from tactile_sr_package)")
        self.w: Dict[str, np.ndarray] = {}
        for key, shape in _sr_specs(self.arch).items():
            v = state.get(key)
            if not isinstance(v, np.ndarray):
                raise ModelError(f"{name}: '{key}' is missing from the network weights")
            if v.shape != shape:
                raise ModelError(f"{name}: '{key}' has shape {tuple(v.shape)}, expected {shape} "
                                 f"(not the {'ESPCN' if self.arch == 'espcn' else 'TaxelFormer'} of tactile_sr)")
            if not np.isfinite(v).all():
                raise ModelError(f"{name}: '{key}' contains NaN or infinity")
            v = v.astype(np.float32)
            if v.ndim == 4:                                  # conv: (O, C, k, k) → (O, C·k·k)
                v = v.reshape(v.shape[0], -1)
            elif key.endswith("bias") and (key.startswith(("inp", "lr", "up", "hr", "out", "to_map"))):
                v = v[:, None]                               # conv bias → (O, 1)
            self.w[key] = v
        self.n_params = int(sum(state[k].size for k in state if isinstance(state[k], np.ndarray)))

    def _res(self, pre: str, x, ca: bool):
        w = self.w
        y = _conv3(_gelu(_conv3(x, w[f"{pre}.b.0.weight"], w[f"{pre}.b.0.bias"])), w[f"{pre}.b.2.weight"],
                   w[f"{pre}.b.2.bias"])
        if ca:                                           # 채널 주의 (RCAN)
            m = y.mean((2, 3))
            a = _gelu(m @ w[f"{pre}.ca.1.weight"].T + w[f"{pre}.ca.1.bias"].T)
            a = 1.0 / (1.0 + np.exp(-(a @ w[f"{pre}.ca.3.weight"].T + w[f"{pre}.ca.3.bias"].T)))
            y = y * a[:, :, None, None]
        return x + np.float32(0.5) * y

    def _espcn(self, x):
        w, n = self.w, len(x)
        f = _sr_feat(x).reshape(n, 4, 4, 3).transpose(0, 3, 1, 2)
        h = _conv3(np.concatenate([f, _sr_coords(n)], 1), w["inp.weight"], w["inp.bias"])
        for i in range(ESPCN_LR):
            h = self._res(f"lr.{i}", h, False)
        h = _shuffle(_conv3(h, w["up.0.weight"], w["up.0.bias"]))
        for i in range(ESPCN_HR):
            h = self._res(f"hr.{i}", h, False)
        return _conv3(h, w["out.weight"], w["out.bias"])

    def _taxelformer(self, x):
        w, n, d = self.w, len(x), TF_D
        t = _gelu(_sr_feat(x) @ w["emb.0.weight"].T + w["emb.0.bias"]) @ w["emb.2.weight"].T + w["emb.2.bias"] + w["pos"]
        hd = d // TF_HEADS
        for i in range(TF_LAYERS):                       # TransformerEncoderLayer(norm_first=True), eval
            L = f"tf.layers.{i}"
            y = _layer_norm(t, w[f"{L}.norm1.weight"], w[f"{L}.norm1.bias"])
            qkv = (y @ w[f"{L}.self_attn.in_proj_weight"].T + w[f"{L}.self_attn.in_proj_bias"])
            q, k, v = (qkv[..., j * d:(j + 1) * d].reshape(n, 16, TF_HEADS, hd).transpose(0, 2, 1, 3) for j in range(3))
            a = _softmax(q @ k.transpose(0, 1, 3, 2) / np.float32(math.sqrt(hd)))
            o = (a @ v).transpose(0, 2, 1, 3).reshape(n, 16, d)
            t = t + o @ w[f"{L}.self_attn.out_proj.weight"].T + w[f"{L}.self_attn.out_proj.bias"]
            y = _layer_norm(t, w[f"{L}.norm2.weight"], w[f"{L}.norm2.bias"])
            t = t + _gelu(y @ w[f"{L}.linear1.weight"].T + w[f"{L}.linear1.bias"]) @ w[f"{L}.linear2.weight"].T \
                + w[f"{L}.linear2.bias"]
        t = _layer_norm(t, w["norm.weight"], w["norm.bias"])
        m = t.transpose(0, 2, 1).reshape(n, d, 4, 4)
        h = _shuffle(_conv3(np.concatenate([m, _sr_coords(n)], 1), w["to_map.weight"], w["to_map.bias"]))
        for i in range(TF_HR):
            h = self._res(f"hr.{i}", h, True)
        return _conv3(h, w["out.weight"], w["out.bias"])

    def predict(self, dC_counts, batch: int = 1024):
        """ΔC (N, 16) [counts], 모니터 칸 순서 → (깊이 (N, 8, 8) [mm], 접촉 확률 (N, 8, 8))."""
        x = (np.asarray(dC_counts, np.float64).reshape(-1, 16) / SR_SCALE).astype(np.float32)
        dep, con = [], []
        for i in range(0, len(x), batch):
            z = self._espcn(x[i:i + batch]) if self.arch == "espcn" else self._taxelformer(x[i:i + batch])
            dep.append(np.logaddexp(np.float32(0.0), z[:, 0]) * np.float32(0.5))   # softplus · 0.5
            con.append(1.0 / (1.0 + np.exp(-z[:, 1])))
        if not dep:
            return np.zeros((0, 8, 8), np.float32), np.zeros((0, 8, 8), np.float32)
        return np.concatenate(dep), np.concatenate(con)


def sr_summary(depth, contact) -> dict:
    """한 프레임 (8, 8) 요약: 최대 깊이 [mm], 접촉 칸 수 · 면적 [mm²], 믿을 만한 접촉 (tactile_sr summarize와 같은 문턱)."""
    n = int((np.asarray(contact) > 0.5).sum())
    dmax = float(np.max(depth))
    return dict(max_depth_mm=dmax, n_cells=n, area_mm2=n * SR_PIX ** 2, reliable=n > 0 and dmax >= SR_RELIABLE_MM)


class SuperRes:
    """프레임(16칸, 모니터 칸 순서 raw counts)을 하나씩 넣으면 8×8 지도를 돌려준다. tactile_sr StreamingSR의 numpy판.

      sr = load_sr("espcn_final.pt")
      sr.set_baseline(frames)                # 아무것도 닿지 않은 raw 프레임들 (N, 16) → 중앙값
      r = sr.push(raw16, t)                  # 처음 두 프레임은 None (3-프레임 중앙값 때문에 1프레임 늦다)
      r["depth"] (8, 8) [mm], r["contact"] (8, 8) [0–1], r["dC"] (16,) [counts], r["air"] 이 프레임이 공중으로 보였나

    track_air (기본 켬): StreamingSR은 기준선을 고정해 두어 드리프트(누름마다 0.7–1.7천 counts)가 쌓이면 닿지 않아도
    접촉을 그린다 (예제 로그 93 s: 공중 프레임의 56 %가 '믿을 만한 접촉'). 그래서 패키지의 오프라인 자동 기준선
    (preprocess.estimate_baseline)을 앞 프레임만 쓰게 바꿔 따라간다: ΣΔC가 max(6σ, 4000 counts) 아래로 0.3 s 넘게
    이어지고 접촉(문턱 이상) 뒤 0.3 s가 지났으면 그 구간(최근 1 s)의 채널별 중앙값을 기준선으로, 그 구간 ΣΔC의 MAD를
    잡음 σ로 쓴다 (σ의 처음 값은 영점 프레임). 같은 로그에서 2.0 % (오프라인 0.9 %)로 준다.
    """

    AIR_GUARD_S, AIR_MIN_S, AIR_SPAN_S = 0.3, 0.3, 1.0
    AIR_SIGMA, AIR_MIN_COUNTS = 6.0, 4000.0

    def __init__(self, net: SRNet, path: str, sha256: str = "", track_air: bool = True):
        self.net, self.path, self.sha256 = net, str(path), sha256
        self.track_air = track_air
        self.base: Optional[np.ndarray] = None
        self.sigma = 0.0                             # ΣΔC 잡음 [counts]
        self.n_rezero = 0                            # 공중에서 기준선을 다시 잡은 횟수 (구간마다 1)
        self.restart()

    def restart(self):
        """글리치 제거 버퍼를 비운다 (프레임이 끊겼을 때). 기준선은 그대로."""
        self.buf = np.zeros((0, 16))
        self._last_busy = -math.inf                  # 마지막으로 문턱을 넘은 시각
        self._air: collections.deque = collections.deque()   # 지금 공중 구간의 (t, x)
        self._air_t0: Optional[float] = None
        self._air_used = False

    def set_baseline(self, frames):
        x = np.asarray(frames, np.float64).reshape(-1, 16)
        self.base = np.median(x, 0)
        s = (x - self.base).sum(1)
        self.sigma = 1.4826 * float(np.median(np.abs(s - np.median(s)))) if len(x) > 2 else 0.0
        self.restart()

    @property
    def threshold(self) -> float:
        return max(self.AIR_SIGMA * self.sigma, self.AIR_MIN_COUNTS)

    def _track(self, t: float, x: np.ndarray) -> bool:
        """공중이면 기준선을 따라간다 (위 설명). 반환: 이 프레임이 공중 구간에 들었나."""
        if abs(float((x - self.base).sum())) >= self.threshold:
            self._last_busy, self._air_t0 = t, None
            self._air.clear()
            return False
        if t - self._last_busy < self.AIR_GUARD_S:
            return False
        if self._air_t0 is None:
            self._air_t0, self._air_used = t, False
        self._air.append((t, x))
        while self._air[0][0] < t - self.AIR_SPAN_S:
            self._air.popleft()
        if t - self._air_t0 >= self.AIR_MIN_S:
            w = np.array([v for _, v in self._air])
            self.base = np.median(w, 0)
            s = (w - self.base).sum(1)
            self.sigma = 1.4826 * float(np.median(np.abs(s - np.median(s))))
            if not self._air_used:
                self._air_used = True
                self.n_rezero += 1
        return True

    def push(self, raw, t: Optional[float] = None) -> Optional[dict]:
        return self.push_many([raw], None if t is None else [t])[0]

    def push_many(self, frames, times=None) -> List[Optional[dict]]:
        """여러 프레임을 차례로. times [s]는 track_air일 때 필요하다 (없으면 기준선을 따라가지 않음)."""
        if self.base is None:
            raise ValueError("set_baseline() first")
        frames = np.asarray(frames, np.float64).reshape(-1, 16)
        buf = np.concatenate([self.buf, frames])
        self.buf = buf[-2:]
        k = len(buf) - len(frames)                   # 이번 프레임 i는 buf[k + i]
        out: List[Optional[dict]] = [None] * len(frames)
        idx = [i for i in range(len(frames)) if k + i >= 2]
        if not idx:
            return out
        x = np.median(np.stack([buf[k + i - 2:k + i + 1] for i in idx]), axis=1)   # 가운데(1프레임 전) 프레임의 값
        dC = np.empty_like(x)
        air = np.zeros(len(idx), bool)
        for j, i in enumerate(idx):
            dC[j] = x[j] - self.base                 # 이 프레임까지의 기준선 (다음 프레임부터 바뀐다)
            if self.track_air and times is not None:
                air[j] = self._track(float(times[i]), x[j])
        depth, contact = self.net.predict(dC)
        for j, i in enumerate(idx):
            out[i] = dict(dC=dC[j], depth=depth[j], contact=contact[j], air=bool(air[j]))
        return out

    @property
    def name(self) -> str:
        return pathlib.Path(self.path).name

    @property
    def arch_name(self) -> str:
        return "ESPCN" if self.net.arch == "espcn" else "TaxelFormer"

    def meta(self) -> dict:
        return {"kind": f"tactile_sr {self.arch_name} 4x4 -> 8x8", "file": self.path, "sha256": self.sha256,
                "arch": self.net.arch, "params": self.net.n_params,
                "input": "dC [counts] = 3-frame median of raw - baseline, baseline = median of the Taxels window zero "
                         "frames, monitor cell order r0c0..r3c3, divided by 1e4 (as tactile_sr StreamingSR)",
                "track_air": (f"baseline follows drift: re-taken in the air (sum of dC below max({self.AIR_SIGMA:g} "
                              f"sigma, {self.AIR_MIN_COUNTS:g} counts) for {self.AIR_MIN_S:g} s, {self.AIR_GUARD_S:g} s "
                              f"after contact; median of the last {self.AIR_SPAN_S:g} s)") if self.track_air else False,
                "output": "indentation depth [mm] and contact probability per 2.75 mm cell (8x8; cell (i, j) = monitor "
                          "cell (i//2, j//2)); contact cell = p > 0.5; reliable contact = max depth >= 0.1 mm",
                "note": "shown live in the Taxels window only; cap.csv keeps the raw values. The model was trained "
                        "for one sensor (tactile_sr model_card.json limits)"}


def load_sr(path) -> SuperRes:
    """tactile_sr의 espcn_final.pt · taxelformer_final.pt (state_dict)를 읽는다."""
    p = pathlib.Path(path)
    if p.is_dir():
        raise ModelError(f"{p.name} is a folder; choose one .pt file (espcn_final.pt or taxelformer_final.pt)")
    sd = read_pt(p)
    if not isinstance(sd, dict):
        raise ModelError(f"{p.name} does not hold network weights (a dict of tensors)")
    if "state" in sd and isinstance(sd.get("state"), dict):
        raise ModelError(f"{p.name} is a slip detector checkpoint. Load it with 'Slip detector'")
    return SuperRes(SRNet(sd, p.name), str(p.resolve()), file_sha256(p))
