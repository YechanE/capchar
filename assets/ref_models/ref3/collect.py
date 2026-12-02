# -*- coding: utf-8 -*-
"""RFT(F/T) + GW_Tactile(16 taxel) 동시 수집.

  python collect.py --list                                  포트 목록
  python collect.py --ft COM5 --tac COM7 --tag rubber       수집 시작

키 (Enter 불필요)
  b      RFT bias (센서에 아무것도 닿지 않은 상태에서) + 택타일 기준값 잡기 (상태줄 표시용)
  1      slip   trial 녹화 시작  (미끄러뜨리기)
  2      stable trial 녹화 시작  (누른 뒤 미끄러뜨리지 않고 수직으로 떼기)
  Space  녹화 정지·저장
         한 trial = 시작 노크 5회 -> 실험 -> 끝 노크 5회 -> Space
  d      녹화 취소 (저장 안 함)
  q      종료 (녹화 중이면 저장 후 종료)

두 센서를 한 프로세스의 두 스레드로 읽고, 모든 샘플에 같은 PC 시계(time.perf_counter, 세션 시작 기준 s)를 찍는다.
택타일 comm_us = 호스트가 잰 프레임당 통신 시간 (타임스탬프 아님, 참고용).

출력  data/<yymmdd>_<tag>/trial_NNN_ft.csv   n, t, Fx, Fy, Fz, Tx, Ty, Tz
      data/<yymmdd>_<tag>/trial_NNN_tac.csv  t, comm_us, b2_34_ch1 ... (16)
      data/<yymmdd>_<tag>/log.csv            trial 별 mode(slip/stable)/시작 시각/길이/샘플 수/속도
"""
import argparse, csv, glob, math, os, re, sys, threading, time
from datetime import datetime

from serial.tools import list_ports

import rft
import tactile

T0 = time.perf_counter()
now = lambda: time.perf_counter() - T0


class Reader(threading.Thread):
    """dev.read() 를 계속 돌며 샘플에 PC 시각을 찍는다. recording 중일 때만 rows 에 쌓음."""

    def __init__(self, dev, make_row):
        super().__init__(daemon=True)
        self.dev, self.make_row = dev, make_row
        self.n = 0                  # 세션 전체 샘플 수 (속도 계산용)
        self.latest = None
        self.rows = []
        self.recording = False
        self.err = None
        self.stop_ev = threading.Event()

    def run(self):
        try:
            while not self.stop_ev.is_set():
                items = self.dev.read()
                t = now()
                for it in items:
                    self.n += 1
                    self.latest = it
                    if self.recording:
                        self.rows.append(self.make_row(self.n, t, it))
        except Exception as e:      # 포트 빠짐 등 -> 상태줄에 표시
            self.err = e

    def begin(self):
        self.rows = []
        self.recording = True

    def end(self):
        self.recording = False
        rows, self.rows = self.rows, []
        return rows


def list_all():
    ps = sorted(list_ports.comports(), key=lambda p: (len(p.device), p.device))
    for p in ps:
        print("  %-6s %s" % (p.device, p.description))
    if not ps:
        print("  (no serial port)")


def next_trial(d):
    nums = [int(m.group(1)) for f in glob.glob(os.path.join(d, "trial_*_ft.csv"))
            if (m := re.search(r"trial_(\d+)_ft\.csv$", f))]
    return max(nums, default=0) + 1


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


LOG_HDR = ["trial", "mode", "start", "dur_s", "n_ft", "n_tac", "ft_hz", "tac_hz"]


def open_log(path):
    """log.csv 가 없으면 만들고, 옛 형식 헤더(예: mode 열 없음)면 현재 형식으로 고쳐 쓴다.
    옛 행은 열 이름대로 옮기고, 이미 현재 형식으로 붙은 행(길이가 같음)은 그대로 둔다."""
    if not os.path.exists(path):
        write_csv(path, LOG_HDR, [])
        return
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    hdr, body = (rows[0], rows[1:]) if rows else ([], [])
    if hdr == LOG_HDR:
        return
    fixed = []
    for r in body:
        if not r:
            continue
        if len(r) == len(LOG_HDR) and len(r) != len(hdr):
            fixed.append(r)                                         # 새 형식으로 붙은 행
        else:
            d = dict(zip(hdr, r))
            fixed.append([d.get(k, "") for k in LOG_HDR])
    write_csv(path, LOG_HDR, fixed)
    print("  log.csv 헤더를 현재 형식으로 고침 (%d행)" % len(fixed))


def keys():
    """눌린 키 하나 (없으면 None). Windows 는 msvcrt, 그 외는 줄 입력(Enter 필요)."""
    if os.name == "nt":
        import msvcrt
        while msvcrt.kbhit():
            k = msvcrt.getwch()
            if k in ("\x00", "\xe0"):       # 방향키 등 2바이트 키 무시
                msvcrt.getwch()
                continue
            return k.lower()
        return None
    import select
    if select.select([sys.stdin], [], [], 0)[0]:
        s = sys.stdin.readline()
        return (s.strip()[:1] or " ").lower()
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ft", help="RFT COM port")
    ap.add_argument("--tac", help="GW_Tactile host COM port")
    ap.add_argument("--tag", default="test", help="세션 이름 (폴더명에 들어감)")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    ap.add_argument("--bus", type=int, help="택타일 보드 bus (1/2, 생략 시 자동)")
    ap.add_argument("--ft-rate", type=int, default=7,
                    help="RFT 출력 속도 코드 %s (기본 7)" % " ".join("%d=%dHz" % kv for kv in rft.RATE_CODES.items()))
    ap.add_argument("--list", action="store_true", help="포트 목록만 출력")
    a = ap.parse_args()

    if a.list or not (a.ft and a.tac):
        print("serial ports:")
        list_all()
        if not a.list:
            print("\n--ft COMx --tac COMy 를 지정하세요.")
        return

    sess = os.path.join(a.out, "%s_%s" % (datetime.now().strftime("%y%m%d"), a.tag))
    os.makedirs(sess, exist_ok=True)
    trial = next_trial(sess)

    print("RFT %s 연결..." % a.ft)
    ft = rft.RFT(a.ft)
    ft.stop(); time.sleep(0.2); ft.ser.reset_input_buffer()
    ft.set_rate(a.ft_rate); time.sleep(0.5)     # 속도 변경 직후(~0.1s)의 start 는 무시됨 (실측) -> 충분히 대기
    ft.ser.reset_input_buffer()
    ft.start()
    print("Tactile %s 연결..." % a.tac)
    tac = tactile.Tactile(a.tac, a.bus)
    print("  bus%d chips %s" % (tac.bus, " ".join("%02X" % c for c in tac.chips)))
    tac.start()

    ft_r = Reader(ft, lambda n, t, v: [n, "%.6f" % t] + ["%.4f" % x for x in v])
    tac_r = Reader(tac, lambda n, t, v: ["%.6f" % t, v[0]] + v[1])
    ft_r.start(); tac_r.start()

    ft_hdr = ["n", "t", "Fx", "Fy", "Fz", "Tx", "Ty", "Tz"]
    tac_hdr = ["t", "comm_us"] + tactile.cell_names(tac.bus)
    log_path = os.path.join(sess, "log.csv")
    open_log(log_path)

    print("\n세션 폴더: %s  (다음 trial %03d)" % (sess, trial))
    print("[b] bias  [1] slip 녹화  [2] stable 녹화  [Space] 정지·저장  [d] 녹화 취소  [q] 종료\n")

    rec_t0 = None
    rec_wall = None
    mode = None
    tac_base = None
    last = (now(), ft_r.n, tac_r.n)
    hz = (0.0, 0.0)

    def stop_rec(save):
        nonlocal trial, rec_t0
        dur = now() - rec_t0
        rows_ft, rows_tac = ft_r.end(), tac_r.end()
        rec_t0 = None
        if not save:
            print("\n  trial %03d 취소됨" % trial)
            return
        name = "trial_%03d" % trial
        write_csv(os.path.join(sess, name + "_ft.csv"), ft_hdr, rows_ft)
        write_csv(os.path.join(sess, name + "_tac.csv"), tac_hdr, rows_tac)
        fhz, thz = len(rows_ft) / dur, len(rows_tac) / dur
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([trial, mode, rec_wall, "%.2f" % dur, len(rows_ft), len(rows_tac), "%.1f" % fhz, "%.1f" % thz])
        print("\n  saved %s [%s]  %.1fs  FT %d (%.0fHz)  TAC %d (%.0fHz)" % (name, mode, dur, len(rows_ft), fhz, len(rows_tac), thz))
        trial += 1

    try:
        while True:
            k = keys()
            if k == "q":
                break
            elif k == "b":
                ft.bias()
                tac_base = tac_r.latest[1] if tac_r.latest else None
                print("\n  bias 설정")
            elif k in ("1", "2") and rec_t0 is None:
                mode = "slip" if k == "1" else "stable"
                ft_r.begin(); tac_r.begin()
                rec_t0, rec_wall = now(), datetime.now().isoformat(timespec="seconds")
                print("\n  ● REC trial %03d [%s] — 노크 5회 -> 실험 -> 노크 5회 -> Space" % (trial, mode.upper()))
            elif k == " ":
                if rec_t0 is None:
                    print("\n  녹화 시작은 [1] slip / [2] stable")
                else:
                    stop_rec(True)
            elif k == "d" and rec_t0 is not None:
                stop_rec(False)

            t = now()
            if t - last[0] >= 5.0 or hz == (0.0, 0.0) and t - last[0] >= 1.0:   # RFT 는 0.42 s 묶음으로 와서 5 s 평균
                hz = ((ft_r.n - last[1]) / (t - last[0]), (tac_r.n - last[2]) / (t - last[0]))
                last = (t, ft_r.n, tac_r.n)
            if tac_base is None and tac_r.latest:
                tac_base = tac_r.latest[1]
            s = ("● REC %-6s %5.1fs" % (mode, t - rec_t0)) if rec_t0 is not None else "  idle             "
            if ft_r.err or tac_r.err:
                s += "  !! %s" % (("FT: %s " % ft_r.err) if ft_r.err else "") + (("TAC: %s" % tac_r.err) if tac_r.err else "")
            if ft_r.latest:
                fx, fy, fz = ft_r.latest[:3]
                s += " | FT %4.0fHz Fz %+6.2f Fxy %5.2f N" % (hz[0], fz, math.hypot(fx, fy))
            if tac_r.latest:
                d = max(abs(x - b) for x, b in zip(tac_r.latest[1], tac_base)) if tac_base else 0
                s += " | TAC %3.0fHz dmax %8d" % (hz[1], d)
            print("\r" + s + "   ", end="", flush=True)
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        if rec_t0 is not None:
            stop_rec(True)
        for r in (ft_r, tac_r):
            r.stop_ev.set()
        ft_r.join(1); tac_r.join(1)
        ft.close(); tac.close()
        print("\n종료.")


if __name__ == "__main__":
    main()
