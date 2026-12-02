# -*- coding: utf-8 -*-
"""실시간 slip 판정기 — 모델 정의 + 전처리 + 판정 규칙 (하드웨어와 무관, realtime.py / replay.py 가 같이 씀).

학습 코드(TIPA_Slip/train_nn.py)와 반드시 같아야 하는 것
  - 4x4 배치 (CHIP_BLOCK / CH_POS = TIPA_Slip/label.py) : raw 프레임 순서(칩 34..37 x ch 1,2,4,5) -> r1c1..r4c4
  - 입력 = [(raw - baseline) / scale_dx , 1차 차분 / scale_dd]  (32ch x win), 윈도우별 진폭 정규화
  - 모델 구조 (CNN)
  - 판정 규칙 (train_nn.alarms): 예측이 idle 을 벗어난 시점 = 접촉 시작. 접촉 시작 후 holdoff 동안 경보 금지,
    그 뒤 P(slip) >= thr 가 k 프레임 연속이면 slip
    (기본 thr 0.9 / k 3 / holdoff 0.15 s, press 증강 5-seed 앙상블 — trial split test 에서 slip 검출 96%,
     지연 중앙값 160 ms, stable 접촉 오경보 10% (약하게 누른 경우 0.5배 10%, 0.2배 18%), idle 오경보 0/분)
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IDLE, STABLE, SLIP = 0, 1, 2
NAMES = ("idle", "stable", "slip")

# ---- 택타일 4x4 배치 — TIPA_Slip/label.py 와 같아야 함 (PCB 확인 후 바꾸면 모델도 다시 학습) ----
CHIP_BLOCK = {0x34: (1, 1), 0x35: (1, 0), 0x36: (0, 1), 0x37: (0, 0)}
CH_POS = {1: (0, 0), 2: (1, 0), 4: (0, 1), 5: (1, 1)}
ADDRS, CHS = (0x34, 0x35, 0x36, 0x37), (1, 2, 4, 5)       # 드라이버가 주는 raw 순서


def grid_order(cells=None):
    """raw 순서 [(addr, ch)] -> r1c1..r4c4 (행 우선) 이 되도록 고르는 인덱스."""
    cells = cells or [(a, c) for a in ADDRS for c in CHS]
    pos = {}
    for j, (a, c) in enumerate(cells):
        br, bc = CHIP_BLOCK[a]
        r, cc = CH_POS[c]
        pos[(br * 2 + r, bc * 2 + cc)] = j
    return np.array([pos[k] for k in sorted(pos)])


ORDER = grid_order()


class CNN(nn.Module):
    """train_nn.CNN 과 같은 구조 (state_dict 그대로 로드)."""

    def __init__(self, cin=32, ncls=3, drop=0.3):
        super().__init__()
        def blk(i, o, d):
            return nn.Sequential(nn.Conv1d(i, o, 5, padding=2 * d, dilation=d), nn.BatchNorm1d(o), nn.ReLU())
        self.f = nn.Sequential(blk(cin, 32, 1), blk(32, 64, 2), blk(64, 64, 4))
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(64, ncls))

    def forward(self, x):
        return self.head(self.f(x).mean(-1))


def load_paths(model_path):
    import glob, os
    if isinstance(model_path, (list, tuple)):
        return list(model_path)
    if os.path.isdir(model_path):
        ps = sorted(glob.glob(os.path.join(model_path, "*.pt")))
        if not ps:
            raise FileNotFoundError("no .pt in %s" % model_path)
        return ps
    return [model_path]


class SlipDetector:
    """프레임을 하나씩 넣으면 (push) 상태를 돌려준다.

      det = SlipDetector("model")              # .pt 하나 / 목록 / 폴더 (폴더면 안의 .pt 전부 앙상블)
      det.set_baseline(frames)              # 아무것도 닿지 않은 상태의 raw 프레임들 (N, 16)
      r = det.push(raw16)                   # 프레임마다. 윈도우가 차기 전엔 None
      r["state"]  "idle" | "contact" | "slip"   (contact = 접촉 중, slip 아님 — stable 또는 아직 판정 전)
      r["onset"]  이번 프레임에 slip 경보가 새로 켜졌으면 True (로봇 쪽 트리거는 이걸 쓰면 됨).
                  경보가 꺼졌다 rearm s 안에 다시 켜지면 같은 slip 으로 보고 onset 을 다시 내지 않음
      r["p"]      [P(idle), P(stable), P(slip)]
      r["t_contact"]  접촉 시작 후 경과 시간 (s)
    """

    def __init__(self, model_path, thr=0.9, k=3, holdoff=0.15, base_tau=20.0, threads=1, rearm=0.5):
        """model_path: .pt 하나, .pt 목록, 또는 .pt 들이 든 폴더 (여러 개면 확률 평균 = 앙상블)."""
        paths = load_paths(model_path)
        cks = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
        ck = cks[0]
        for c in cks:
            if c.get("model", "cnn") != "cnn":
                raise ValueError("only the CNN model is supported (got %s)" % c.get("model"))
            if c["win"] != ck["win"] or not np.allclose(c["scale_dx"], ck["scale_dx"]):
                raise ValueError("ensemble models must share win / scale (same training trials)")
        torch.set_num_threads(threads)
        self.nets = []
        for c in cks:
            net = CNN()
            net.load_state_dict(c["state"])
            net.eval()
            self.nets.append(net)
        self.paths = paths
        self.win = int(ck["win"])
        self.amp = bool(ck["amp_norm"])
        self.sdx = np.asarray(ck["scale_dx"], np.float64)
        self.sdd = np.asarray(ck["scale_dd"], np.float64)
        self.fs = float(ck.get("fs", 119.0))
        self.thr, self.k = thr, k
        self.hold_n = int(round(holdoff * self.fs))           # holdoff 를 프레임 수로 (PC 도착 시각은 묶음 도착이라 덜 정확)
        self.alpha = 1.0 / (base_tau * self.fs) if base_tau > 0 else 0.0
        self.rearm_n = int(round(rearm * self.fs))
        self.last_alarm = -10 ** 9                            # 마지막으로 경보가 켜져 있던 프레임
        self.base = None
        self.buf = np.zeros((self.win + 1, 16))               # 차분 때문에 1 프레임 더
        self.n = 0
        self._reset_decision()

    # ---------------------------------------------------------------- baseline
    def set_baseline(self, frames, grid_ordered=False):
        """정지 레벨 = 중앙값. 반환: 정지 구간의 최대 |Δ| / scale (1 을 넘으면 그동안 뭔가 닿았을 가능성)."""
        X = np.asarray(frames, np.float64)
        if not grid_ordered:
            X = X[:, ORDER]
        self.base = np.median(X, 0)
        self._reset_decision()
        return float(np.max(np.abs(X - self.base) / self.sdx))

    def _reset_decision(self):
        self.t_on = None          # 접촉 시작 프레임 번호
        self.run = 0              # P(slip) >= thr 연속 프레임 수
        self.alarm = False
        self.idle_run = 0

    # ---------------------------------------------------------------- 프레임 처리
    @torch.no_grad()
    def push(self, raw, grid_ordered=False):
        x = np.asarray(raw, np.float64)
        if not grid_ordered:
            x = x[ORDER]
        self.buf[:-1] = self.buf[1:]
        self.buf[-1] = x
        self.n += 1
        if self.base is None or self.n < self.win + 1:
            return None

        dx = self.buf - self.base
        a = dx[1:] / self.sdx
        d = np.diff(dx, axis=0) / self.sdd
        z = torch.from_numpy(np.concatenate([a, d], 1).T[None].astype(np.float32))   # (1, 32, win)
        if self.amp:
            z = z / z[:, :16].abs().amax(dim=(1, 2), keepdim=True).clamp_min(1.0)
        p = torch.stack([F.softmax(n(z), -1)[0] for n in self.nets]).mean(0).numpy()

        prev = self.alarm
        if p.argmax() == IDLE:
            self.t_on, self.run, self.alarm = None, 0, False
            self.idle_run += 1
            # 느린 baseline 추적: 윈도우 전체가 idle 로 판정되는 동안만, 아주 천천히
            if self.alpha and self.idle_run >= self.win and np.all(np.abs(a[-1]) < 1.0):
                self.base += self.alpha * (x - self.base)
        else:
            self.idle_run = 0
            if self.t_on is None:
                self.t_on = self.n
            self.run = self.run + 1 if p[SLIP] >= self.thr else 0
            self.alarm = self.run >= self.k and self.n - self.t_on >= self.hold_n
        state = "slip" if self.alarm else ("idle" if self.t_on is None else "contact")
        onset = self.alarm and not prev and self.n - self.last_alarm > self.rearm_n
        if self.alarm:
            self.last_alarm = self.n
        return dict(p=p, state=state, onset=onset,
                    t_contact=0.0 if self.t_on is None else (self.n - self.t_on) / self.fs)
