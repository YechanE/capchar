# -*- coding: utf-8 -*-
"""실시간 slip 판정 GUI (tkinter — 추가 설치 없음).

  python gui.py                         포트를 고르고 [연결]
  python gui.py --tac COM7              바로 연결
  python gui.py --sim ../TIPA_Slip/data/261104_slip_pen/trial_003_tac.csv     센서 없이 녹화 파일 반복 재생

화면
  - 맨 위 상태: IDLE (회색) / CONTACT (파랑, 접촉 중이지만 slip 아님) / SLIP (빨강, 경보가 짧아도 0.6 s 유지)
  - 왼쪽: 4x4 택타일 (Δ / scale) — 얼마나 세게 누르는지
  - 오른쪽 위: 최근 10 s 의 P(slip) (빨강), P(stable) (파랑), 임계값 (점선), 아래 띠 = 판정 상태
  - 오른쪽 아래: 최근 10 s 의 최대 |Δ| / scale (누르는 세기)
  - 아래: baseline 다시 잡기, 녹화 (raw 를 recordings/ 에 저장 -> replay.py 로 재생 가능), 임계값 / holdoff 조절

키: b = baseline, r = 녹화 시작/정지
"""
import argparse, collections, csv, os, sys, threading, time
from datetime import datetime
import tkinter as tk
from tkinter import ttk

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "driver"))

import numpy as np
from serial.tools import list_ports

import tactile
from slipnet import SlipDetector
from realtime import SimTactile

T0 = time.perf_counter()
now = lambda: time.perf_counter() - T0

C_STATE = {"idle": "#9aa0a6", "contact": "#1a73e8", "slip": "#d93025"}
TXT_STATE = {"idle": "IDLE", "contact": "CONTACT", "slip": "SLIP"}
SPAN = 10.0                     # 그래프 시간 폭 (s)
FONT = "Segoe UI"


class Worker(threading.Thread):
    """센서 읽기 + 판정 (GUI 와 다른 스레드). 결과는 q 에 쌓고 GUI 가 주기적으로 가져감."""

    def __init__(self, det, make_dev, calib_s, loop_sim=False):
        super().__init__(daemon=True)
        self.det, self.make_dev, self.calib_s, self.loop_sim = det, make_dev, calib_s, loop_sim
        self.q = collections.deque()
        self.status, self.err = "연결 중...", None
        self.want_calib, self.stop_ev = False, threading.Event()
        self.recording, self.rows, self.bus = False, [], 2
        self.dx = None                  # 최근 프레임 Δ/scale (4x4 행 우선)
        self.calib_dev = None
        self.n, self.inf_ms = 0, 0.0

    def run(self):
        try:
            while not self.stop_ev.is_set():
                dev = self.make_dev()
                self.bus = getattr(dev, "bus", 2)
                dev.start()
                try:
                    self._calibrate(dev)
                    self._loop(dev)
                except KeyboardInterrupt:          # SimTactile: 파일 끝
                    if not self.loop_sim:
                        self.status = "재생 끝"
                        return
                finally:
                    dev.close()
        except Exception as e:
            self.err = "%s: %s" % (type(e).__name__, e)

    def _read(self, dev):
        frames = dev.read()
        t = now()
        if self.recording:
            self.rows += [["%.6f" % t, us] + list(v) for us, v in frames]
        return t, frames

    def _calibrate(self, dev):
        self.status = "baseline: %.1f s 동안 센서에서 손 떼기..." % self.calib_s
        frames, t_end = [], time.perf_counter() + self.calib_s
        while time.perf_counter() < t_end and not self.stop_ev.is_set():
            frames += [v for _, v in self._read(dev)[1]]
        if len(frames) < 10:
            raise IOError("baseline: 프레임 %d 개 — 센서 스트림 확인" % len(frames))
        self.calib_dev = self.det.set_baseline(frames)
        self.status = "running"

    def _loop(self, dev):
        det = self.det
        while not self.stop_ev.is_set():
            if self.want_calib:
                self.want_calib = False
                self._calibrate(dev)
            t, frames = self._read(dev)
            for _, vals in frames:
                t0 = time.perf_counter()
                r = det.push(vals)
                self.inf_ms = 0.95 * self.inf_ms + 0.05 * (time.perf_counter() - t0) * 1000
                self.n += 1
                if r is None:
                    continue
                self.dx = (det.buf[-1] - det.base) / det.sdx
                self.q.append((t, r["state"], r["p"][1], r["p"][2], float(np.abs(self.dx).max()),
                               r["onset"], r["t_contact"]))


class App:
    def __init__(self, root, a):
        self.root, self.a = root, a
        self.det = SlipDetector(a.model, a.thr, a.k, a.holdoff, a.base_tau)
        self.worker = None
        n = int(SPAN * self.det.fs * 1.2)
        self.hist = {k: collections.deque(maxlen=n) for k in ("t", "state", "ps", "pst", "dmax")}
        self.flash_until, self.slips, self.last_state = 0.0, 0, "idle"
        self.rate = (now(), 0, 0.0)
        root.title("Slip detection")
        root.configure(bg="white")
        self._build()
        root.bind("<Key-b>", lambda e: self.baseline())
        root.bind("<Key-r>", lambda e: self.toggle_rec())
        root.protocol("WM_DELETE_WINDOW", self.close)
        if a.sim:
            self.connect(sim=a.sim)
        elif a.tac:
            self.port.set(a.tac)
            self.connect()
        self.tick()

    # ---------------------------------------------------------------- 화면 구성
    def _build(self):
        r = self.root
        top = tk.Frame(r, bg="white")
        top.pack(fill="x", padx=10, pady=(8, 4))
        tk.Label(top, text="포트", bg="white", font=(FONT, 10)).pack(side="left")
        ports = [p.device for p in sorted(list_ports.comports(), key=lambda p: (len(p.device), p.device))]
        self.port = tk.StringVar(value=ports[-1] if ports else "")
        self.port_cb = ttk.Combobox(top, textvariable=self.port, values=ports, width=8)
        self.port_cb.pack(side="left", padx=4)
        self.btn_conn = ttk.Button(top, text="연결", command=self.connect)
        self.btn_conn.pack(side="left")
        self.lbl_status = tk.Label(top, text="연결 안 됨", bg="white", fg="#5f6368", font=(FONT, 10), anchor="w")
        self.lbl_status.pack(side="left", padx=12, fill="x", expand=True)

        self.banner = tk.Label(r, text="—", font=(FONT, 36, "bold"), fg="white", bg=C_STATE["idle"], height=1)
        self.banner.pack(fill="x", padx=10, pady=4)
        self.lbl_count = tk.Label(r, text="", bg="white", font=(FONT, 11))
        self.lbl_count.pack(fill="x", padx=10)

        mid = tk.Frame(r, bg="white")
        mid.pack(fill="both", expand=True, padx=10, pady=6)
        left = tk.Frame(mid, bg="white")
        left.pack(side="left", fill="y")
        tk.Label(left, text="택타일 Δ / scale", bg="white", font=(FONT, 10)).pack(anchor="w")
        self.cell = 62
        self.heat = tk.Canvas(left, width=4 * self.cell + 2, height=4 * self.cell + 2, bg="white", highlightthickness=0)
        self.heat.pack()
        self.cells = []
        for i in range(16):
            rr, cc = divmod(i, 4)
            x0, y0 = 1 + cc * self.cell, 1 + rr * self.cell
            rect = self.heat.create_rectangle(x0, y0, x0 + self.cell - 3, y0 + self.cell - 3, fill="#f1f3f4", outline="")
            txt = self.heat.create_text(x0 + self.cell / 2 - 1, y0 + self.cell / 2 - 1, text="", font=(FONT, 11, "bold"))
            self.cells.append((rect, txt))
        tk.Label(left, text="최근 slip 경보", bg="white", font=(FONT, 10)).pack(anchor="w", pady=(10, 0))
        self.events = tk.Listbox(left, height=7, font=("Consolas", 10), activestyle="none", relief="flat", bg="#f8f9fa")
        self.events.pack(fill="x")

        right = tk.Frame(mid, bg="white")
        right.pack(side="left", fill="both", expand=True, padx=(12, 0))
        tk.Label(right, text="확률 (최근 %.0f s)   빨강 P(slip) · 파랑 P(stable) · 점선 임계값" % SPAN,
                 bg="white", font=(FONT, 10)).pack(anchor="w")
        self.plot = tk.Canvas(right, width=640, height=230, bg="#fbfbfb", highlightthickness=0)
        self.plot.pack(fill="both", expand=True)
        tk.Label(right, text="누르는 세기: 최대 |Δ| / scale", bg="white", font=(FONT, 10)).pack(anchor="w", pady=(6, 0))
        self.plot2 = tk.Canvas(right, width=640, height=110, bg="#fbfbfb", highlightthickness=0)
        self.plot2.pack(fill="x")

        bot = tk.Frame(r, bg="white")
        bot.pack(fill="x", padx=10, pady=(4, 10))
        ttk.Button(bot, text="Baseline 다시 (b)", command=self.baseline).pack(side="left")
        self.rec_label = tk.StringVar(value="stable")
        tk.Label(bot, text="   녹화 라벨", bg="white", font=(FONT, 10)).pack(side="left")
        ttk.Combobox(bot, textvariable=self.rec_label, values=["stable", "slip", "free"], width=7,
                     state="readonly").pack(side="left", padx=4)
        self.btn_rec = ttk.Button(bot, text="● 녹화 (r)", command=self.toggle_rec)
        self.btn_rec.pack(side="left")
        self.thr = tk.DoubleVar(value=self.det.thr)
        self.hold = tk.DoubleVar(value=self.det.hold_n / self.det.fs * 1000)
        for txt, var, lo, hi, res in (("   임계값", self.thr, 0.5, 0.99, 0.01), ("   holdoff ms", self.hold, 0, 300, 10)):
            tk.Label(bot, text=txt, bg="white", font=(FONT, 10)).pack(side="left")
            tk.Scale(bot, variable=var, from_=lo, to=hi, resolution=res, orient="horizontal", length=130,
                     bg="white", highlightthickness=0, command=lambda _v: self.apply_params()).pack(side="left")

    # ---------------------------------------------------------------- 동작
    def connect(self, sim=None):
        if self.worker and self.worker.is_alive():
            return
        if sim:
            make = lambda: SimTactile(sim, self.a.speed)
            self.lbl_status.config(text="SIM " + os.path.basename(sim))
        else:
            port = self.port.get()
            if not port:
                self.lbl_status.config(text="포트를 고르세요")
                return
            make = lambda: tactile.Tactile(port, self.a.bus)
        calib = (1.0 / self.a.speed) if sim else self.a.calib     # 녹화 파일은 처음 1 s 만 비접촉 보장
        self.worker = Worker(self.det, make, calib, loop_sim=bool(sim))
        self.worker.start()
        self.btn_conn.state(["disabled"])
        self.port_cb.state(["disabled"])

    def baseline(self):
        if self.worker:
            self.worker.want_calib = True

    def apply_params(self):
        self.det.thr = float(self.thr.get())
        self.det.hold_n = int(round(self.hold.get() / 1000 * self.det.fs))

    def toggle_rec(self):
        w = self.worker
        if not w:
            return
        if not w.recording:
            w.rows = []
            w.recording = True
            self.rec_t0 = now()
            self.btn_rec.config(text="■ 정지·저장 (r)")
            return
        w.recording = False
        rows, w.rows = w.rows, []
        self.btn_rec.config(text="● 녹화 (r)")
        if not rows:
            return
        d = os.path.join(HERE, "recordings")
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, "%s_%s_tac.csv" % (datetime.now().strftime("%y%m%d_%H%M%S"), self.rec_label.get()))
        with open(path, "w", newline="") as f:
            cw = csv.writer(f)
            cw.writerow(["t", "comm_us"] + tactile.cell_names(w.bus))
            cw.writerows(rows)
        self.events.insert(0, "저장 %s (%d)" % (os.path.basename(path), len(rows)))

    def close(self):
        if self.worker:
            if self.worker.recording:
                self.toggle_rec()
            self.worker.stop_ev.set()
            self.worker.join(2)
        self.root.destroy()

    # ---------------------------------------------------------------- 화면 갱신 (30 Hz)
    def tick(self):
        try:
            self._update()
        finally:
            self.root.after(33, self.tick)

    def _update(self):
        w, h, tn = self.worker, self.hist, now()
        if w is None:
            return
        while w.q:
            t, st, pst, ps, dmax, onset, tc = w.q.popleft()
            for k, v in (("t", t), ("state", st), ("ps", ps), ("pst", pst), ("dmax", dmax)):
                h[k].append(v)
            self.last_state = st
            if onset:
                self.slips += 1
                self.flash_until = tn + 0.6
                self.events.insert(0, "%s  접촉 %4.0f ms  P %.2f" % (datetime.now().strftime("%H:%M:%S"), tc * 1000, ps))
                self.events.delete(50, "end")

        # 상태줄
        if w.err:
            self.lbl_status.config(text="오류: " + w.err, fg="#d93025")
            self.btn_conn.state(["!disabled"]); self.port_cb.state(["!disabled"])
            self.worker = None
            return
        t0, n0, hz = self.rate
        if tn - t0 >= 1.0:
            hz = (w.n - n0) / (tn - t0)
            self.rate = (tn, w.n, hz)
        s = w.status if w.status != "running" else "%.0f Hz · 추론 %.2f ms · baseline 편차 %.2f%s" % (
            hz, w.inf_ms, w.calib_dev or 0, "  (1 초과: 닿아 있었으면 b)" if (w.calib_dev or 0) > 1 else "")
        if w.recording:
            s = "● REC %.0f s   " % (tn - self.rec_t0) + s
        self.lbl_status.config(text=s, fg="#d93025" if w.recording else "#5f6368")

        # 상태 배너
        st = "slip" if tn < self.flash_until else self.last_state
        if w.status != "running":
            self.banner.config(text="…", bg=C_STATE["idle"])
        else:
            self.banner.config(text=TXT_STATE[st], bg=C_STATE[st])
        self.lbl_count.config(text="slip 경보 %d 회" % self.slips)

        # 히트맵
        if w.dx is not None:
            for (rect, txt), v in zip(self.cells, w.dx):
                a = min(abs(v) / 8.0, 1.0)
                c = (217, 48, 37) if v > 0 else (26, 115, 232)
                col = "#%02x%02x%02x" % tuple(int(255 + (x - 255) * a) for x in c)
                self.heat.itemconfig(rect, fill=col)
                self.heat.itemconfig(txt, text="%.1f" % (v if abs(v) >= 0.05 else 0.0),
                                     fill="white" if a > 0.6 else "#202124")

        self._draw_plots(tn)

    def _draw_plots(self, tn):
        h = self.hist
        for cv in (self.plot, self.plot2):
            cv.delete("dyn")
        if len(h["t"]) < 2:
            return
        t = np.fromiter(h["t"], float)
        keep = t >= tn - SPAN
        if keep.sum() < 2:
            return
        t = t[keep]
        W, H = self.plot.winfo_width(), self.plot.winfo_height()
        band = 14
        x = (t - (tn - SPAN)) / SPAN * (W - 2) + 1
        step = max(1, len(x) // 700)

        def ys(v, top, bot, vmax):
            return bot - np.clip(v / vmax, 0, 1) * (bot - top)

        # 상태 띠
        state = np.array(h["state"], dtype=object)[keep]
        i0 = 0
        for i in range(1, len(state) + 1):
            if i == len(state) or state[i] != state[i0]:
                if state[i0] != "idle":
                    self.plot.create_rectangle(x[i0], H - band, x[i - 1] + 1, H, fill=C_STATE[state[i0]],
                                               outline="", tags="dyn")
                i0 = i
        top, bot = 6, H - band - 4
        yt = ys(self.det.thr, top, bot, 1.0)
        self.plot.create_line(0, yt, W, yt, dash=(4, 3), fill="#5f6368", tags="dyn")
        for key, col in (("pst", "#1a73e8"), ("ps", "#d93025")):
            v = np.fromiter(h[key], float)[keep]
            y = ys(v, top, bot, 1.0)
            pts = np.column_stack([x[::step], y[::step]]).ravel().tolist()
            self.plot.create_line(*pts, fill=col, width=2, tags="dyn")
        for tick in range(int(np.ceil(tn - SPAN)), int(tn) + 1):
            xt = (tick - (tn - SPAN)) / SPAN * (W - 2) + 1
            self.plot.create_line(xt, H - band, xt, H - band - 4, fill="#bdc1c6", tags="dyn")

        W2, H2 = self.plot2.winfo_width(), self.plot2.winfo_height()
        x2 = (t - (tn - SPAN)) / SPAN * (W2 - 2) + 1
        d = np.fromiter(h["dmax"], float)[keep]
        vmax = max(4.0, float(d.max()) * 1.1)
        y2 = ys(d, 6, H2 - 4, vmax)
        pts = np.column_stack([x2[::step], y2[::step]]).ravel().tolist()
        self.plot2.create_line(*pts, fill="#202124", width=2, tags="dyn")
        self.plot2.create_text(W2 - 4, 4, text="max %.1f" % vmax, anchor="ne", fill="#80868b", font=(FONT, 9), tags="dyn")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tac", help="GW_Tactile 호스트 COM 포트 (주면 바로 연결)")
    ap.add_argument("--bus", type=int)
    ap.add_argument("--sim", help="센서 대신 녹화된 trial_NNN_tac.csv 반복 재생")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--model", default=os.path.join(HERE, "model"))
    ap.add_argument("--thr", type=float, default=0.9)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--holdoff", type=float, default=0.15)
    ap.add_argument("--calib", type=float, default=2.0)
    ap.add_argument("--base-tau", type=float, default=20.0)
    a = ap.parse_args()
    root = tk.Tk()
    root.geometry("1040x680")
    App(root, a)
    root.mainloop()


if __name__ == "__main__":
    main()
