# -*- coding: utf-8 -*-
"""GW_Tactile 16 taxel -> 실시간 idle / contact / SLIP 판정.

  python realtime.py --list                         COM 포트 목록
  python realtime.py --tac COM7                     실행 (시작할 때 센서에서 손 떼기 — baseline 잡음)
  python realtime.py --tac COM7 --log run.csv       프레임별 결과도 저장
  python realtime.py --sim ../TIPA_Slip/data/261104_slip_pen/trial_003_tac.csv
                                                    센서 없이: 녹화 파일을 실제 속도로 흘려서 같은 루프 실행

키 (Enter 불필요): b = baseline 다시 잡기 (아무것도 닿지 않은 상태에서), q = 종료

판정 (slipnet.SlipDetector)
  - 접촉 시작 후 --holdoff 초 동안은 slip 경보를 내지 않음 (접촉 초반엔 slip/stable 구분이 안 됨)
  - 그 뒤 P(slip) >= --thr 가 --k 프레임 연속이면 SLIP
  - 기본값 (thr 0.9, k 3, holdoff 0.15 s): 학습에 안 쓴 trial 기준 slip 검출 96%, 접촉 시작부터 지연 중앙값 160 ms,
    stable 접촉 오경보 10%, idle 오경보 0/분.  holdoff 를 줄이면 빨라지지만 stable 오경보가 늘어남 (README 표)
  - 화면으로 보려면 gui.py

로봇 연동: on_slip() 만 고치면 됨 (SLIP 이 새로 켜지는 프레임에서 한 번 호출).
"""
import argparse, csv, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "driver"))

import numpy as np
from serial.tools import list_ports

import tactile                                   # driver/tactile.py (TIPA_Slip 과 같은 것)
from slipnet import SlipDetector, NAMES

T0 = time.perf_counter()
now = lambda: time.perf_counter() - T0


def on_slip(t, r):
    """SLIP 경보가 새로 켜질 때 한 번 호출. 여기에 그리퍼 힘 올리기 등을 넣으면 됨."""
    print("\n  >>> SLIP  t=%.2fs  (contact %.0f ms, P(slip) %.2f)" % (t, r["t_contact"] * 1000, r["p"][2]))


class SimTactile:
    """녹화된 trial_NNN_tac.csv 를 원래 속도로 내보내는 가짜 센서 (Tactile 과 같은 read/close)."""

    def __init__(self, path, speed=1.0):
        from replay import load_raw
        self.t, self.X = load_raw(path)
        self.t = (self.t - self.t[0]) / speed
        self.bus, self.chips, self.i, self.t0 = 2, [0x34, 0x35, 0x36, 0x37], 0, None

    def start(self):
        self.t0 = time.perf_counter()

    def read(self):
        if self.i >= len(self.t):
            raise KeyboardInterrupt                      # 파일 끝 -> 종료
        time.sleep(0.004)
        j = np.searchsorted(self.t, time.perf_counter() - self.t0, "right")
        out = [(0, [int(v) for v in x]) for x in self.X[self.i:j]]
        self.i = max(self.i, j)
        return out

    def close(self):
        pass


def keys():
    if os.name == "nt":
        import msvcrt
        while msvcrt.kbhit():
            k = msvcrt.getwch()
            if k in ("\x00", "\xe0"):
                msvcrt.getwch()
                continue
            return k.lower()
        return None
    import select
    if select.select([sys.stdin], [], [], 0)[0]:
        return (sys.stdin.readline().strip()[:1] or " ").lower()
    return None


def calibrate(tac, det, sec):
    """sec 초 동안 프레임을 모아 baseline. 그동안 뭔가 닿았으면 경고."""
    print("  baseline: %.1f s 동안 센서에 아무것도 닿지 않게 하세요..." % sec, flush=True)
    frames, t_end = [], time.perf_counter() + sec
    while time.perf_counter() < t_end:
        frames += [v for _, v in tac.read()]
    if len(frames) < 10:
        raise IOError("calibration: frames %d — 센서 스트림 확인" % len(frames))
    dev = det.set_baseline(frames)
    print("  baseline OK (%d frames, max|d|/scale %.2f)%s" %
          (len(frames), dev, "  !! 1 을 넘음 — 닿아 있었으면 b 로 다시 잡기" if dev > 1.0 else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tac", help="GW_Tactile 호스트(ESP32-C3) COM 포트")
    ap.add_argument("--bus", type=int, help="택타일 보드 bus (1/2, 생략 시 자동)")
    ap.add_argument("--model", default=os.path.join(HERE, "model"), help=".pt 하나 또는 .pt 폴더 (앙상블)")
    ap.add_argument("--thr", type=float, default=0.9, help="P(slip) 임계값")
    ap.add_argument("--k", type=int, default=3, help="연속 프레임 수")
    ap.add_argument("--holdoff", type=float, default=0.15, help="접촉 시작 후 경보 금지 시간 (s)")
    ap.add_argument("--calib", type=float, default=2.0, help="baseline 잡는 시간 (s)")
    ap.add_argument("--base-tau", type=float, default=20.0, help="idle 동안 baseline 추적 시정수 (s, 0 = 끄기)")
    ap.add_argument("--log", help="프레임별 결과 CSV (t, state, P, raw 16)")
    ap.add_argument("--sim", help="센서 대신 녹화된 trial_NNN_tac.csv 재생")
    ap.add_argument("--speed", type=float, default=1.0, help="--sim 재생 배속")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    if a.list or not (a.tac or a.sim):
        for p in sorted(list_ports.comports(), key=lambda p: (len(p.device), p.device)):
            print("  %-6s %s" % (p.device, p.description))
        if not a.list:
            print("\n--tac COMx 를 지정하세요.")
        return

    det = SlipDetector(a.model, a.thr, a.k, a.holdoff, a.base_tau)
    print("model %s  (win %d = %.2f s @ %.0f Hz)  thr %.2f  k %d  holdoff %.0f ms" %
          (a.model, det.win, det.win / det.fs, det.fs, a.thr, a.k, a.holdoff * 1000))
    if a.sim:
        print("SIM %s (x%.1f)" % (a.sim, a.speed))
        tac = SimTactile(a.sim, a.speed)
    else:
        print("Tactile %s 연결..." % a.tac)
        tac = tactile.Tactile(a.tac, a.bus)
    print("  bus%d chips %s" % (tac.bus, " ".join("%02X" % c for c in tac.chips)))
    tac.start()

    logf = logw = None
    if a.log:
        logf = open(a.log, "w", newline="")
        logw = csv.writer(logf)
        logw.writerow(["t", "state", "p_idle", "p_stable", "p_slip"] + tactile.cell_names(tac.bus))

    n_frames, n_slip, last_ui, rate = 0, 0, 0.0, (now(), 0)
    hz, inf_ms, r = 0.0, 0.0, None
    try:
        calibrate(tac, det, 1.0 / a.speed if a.sim else a.calib)     # 녹화 파일은 1.5 s 부터 노크가 있을 수 있음
        print("[b] baseline 다시 잡기  [q] 종료\n")
        while True:
            k = keys()
            if k == "q":
                break
            if k == "b":
                print()
                calibrate(tac, det, a.calib)
                continue
            frames = tac.read()
            t = now()
            for _, vals in frames:
                t0 = time.perf_counter()
                r = det.push(vals)
                inf_ms = 0.9 * inf_ms + 0.1 * (time.perf_counter() - t0) * 1000
                n_frames += 1
                if r is None:
                    continue
                if r["onset"]:
                    n_slip += 1
                    on_slip(t, r)
                if logw:
                    logw.writerow(["%.6f" % t, r["state"]] + ["%.4f" % v for v in r["p"]] + list(vals))
            if t - last_ui >= 0.05 and r is not None:
                last_ui = t
                if t - rate[0] >= 1.0:
                    hz, rate = (n_frames - rate[1]) / (t - rate[0]), (t, n_frames)
                st = {"idle": "  idle   ", "contact": " CONTACT ", "slip": "## SLIP ##"}[r["state"]]
                bar = lambda v: "#" * int(round(v * 10)) + "." * (10 - int(round(v * 10)))
                print("\r%s | P stable %s %.2f  slip %s %.2f | %3.0f Hz  infer %.2f ms  slips %d   " %
                      (st, bar(r["p"][1]), r["p"][1], bar(r["p"][2]), r["p"][2], hz, inf_ms, n_slip),
                      end="", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        tac.close()
        if logf:
            logf.close()
        print("\n종료. slip 경보 %d 회" % n_slip)


if __name__ == "__main__":
    main()
