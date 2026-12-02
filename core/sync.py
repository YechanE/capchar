"""로봇 좌표와 로드셀(RFT) 샘플의 시각 맞추기.

문제
    ft.csv는 RFT 샘플마다(1 kHz), robot.csv는 로봇 제어기 샘플마다(UR5e 500 Hz, CB3 125 Hz) 쌓인다.
    둘 다 PC 시계(time.perf_counter)를 쓰지만, robot.csv의 PC 시각은 "PC가 값을 읽은 때"라서 실제로
    로봇이 그 자세에 있던 때보다 늦다(RTDE 전송 + 읽기 주기만큼, 보통 0–4 ms).

방법
    1) ClockMap (기록 중, 로봇 기록 스레드): 제어기 시각 t_ctrl과 PC가 읽은 시각 t_pc의 차이
       d = t_pc − t_ctrl은 "고정 시계 차이 + 매번 다른 지연(≥ 0)"이다. 최근 window_s 초 동안의 최솟값을
       시계 차이로 보면 지연이 가장 작았던 샘플에 맞춰진다. t_sync = t_ctrl + min(d) − robot_latency_s.
       두 시계의 속도 차(수십 ppm)는 창이 짧아 무시할 수 있다(2 s 창이면 0.1 ms 미만).
    2) make_synced (기록이 끝난 뒤): ft.csv의 샘플마다 robot.csv의 자세를 t_sync 기준으로 보간해
       sync.csv에 한 줄씩 쓴다. 위치·속도는 선형, 회전은 Slerp(회전벡터 표현이 θ와 θ−2π로 바뀌어도 맞게).
       로봇 샘플과 가장 먼 ft 행의 간격(robot_gap_ms)도 같이 적는다.

    3) 촉각 센서 (cap.csv): ft 행마다 그 시각 이전의 마지막 Cap 프레임 값(c00 … c15)과 그 프레임의 나이 cap_age_ms를
       붙인다 (보간하지 않음: 프레임이 바뀌는 순간을 흐리지 않게). 0.5 s보다 오래된 프레임은 빈칸.

RFT 쪽 시각은 USB 묶음이 PC에 도착한 시각에서 공칭 주기만큼 앞당긴 값이다. USB 지연(latency timer)만큼
늦을 수 있으므로 실측하면 rft_latency_s로 뺀다 (계획서 §12 P1의 rft_rate_test로 잰다). 기본 0.
"""

from __future__ import annotations

import collections
import json
import pathlib
from typing import Optional

import numpy as np


class ClockMap:
    """제어기 시각 → PC 시각. 기록 스레드 하나에서만 부른다."""

    def __init__(self, window_s: float = 2.0, robot_latency_s: float = 0.0):
        self.window_s = window_s
        self.robot_latency_s = robot_latency_s
        self._d = collections.deque()               # (t_ctrl, d) — d가 단조 증가하도록 유지 (슬라이딩 최솟값)
        self.n = 0
        self.lag_sum = 0.0                          # 읽기 지연 통계 (t_pc − t_sync)
        self.lag_max = 0.0

    def update(self, t_pc: float, t_ctrl: float) -> float:
        d = t_pc - t_ctrl
        q = self._d
        while q and q[-1][1] >= d:
            q.pop()
        q.append((t_ctrl, d))
        while q[0][0] < t_ctrl - self.window_s:
            q.popleft()
        t_sync = t_ctrl + q[0][1] - self.robot_latency_s
        lag = t_pc - t_sync
        self.n += 1
        self.lag_sum += lag
        self.lag_max = max(self.lag_max, lag)
        return t_sync

    def stats(self) -> dict:
        return {"robot_samples": self.n, "read_lag_mean_ms": round(self.lag_sum / self.n * 1e3, 3) if self.n else None,
                "read_lag_max_ms": round(self.lag_max * 1e3, 3)}


def _contact_heights(run: pathlib.Path, times: np.ndarray) -> np.ndarray:
    """측정별 접촉 검출 높이를 이벤트 시각으로 대응시킨다. 이동·종료 시 기준 해제."""
    import pandas as pd

    result = np.full(len(times), np.nan)
    path = run / "events.csv"
    if not path.exists():
        return result
    try:
        events = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return result
    if not {"t", "event", "note"} <= set(events.columns):
        return result
    resets = {"MOVE", "IDLE", "RUN_START", "RUN_DONE", "DRY_RUN_START", "TEACH_PROBE", "PAUSED",
              "TRIP", "ESTOP", "ABORTED", "ERROR"}
    events = events.loc[events["event"].isin(resets | {"CONTACT"})].dropna(subset=["t"])
    events = events.sort_values("t", kind="stable")
    if events.empty:
        return result
    heights = []
    for _, event in events.iterrows():
        height = np.nan
        if event["event"] == "CONTACT":
            try:
                note = json.loads(event["note"])
                height = float(note["h_um"]) / 1000.0
                if not np.isfinite(height):
                    height = np.nan
            except (ValueError, TypeError, KeyError):
                pass
        heights.append(height)
    indices = np.searchsorted(events["t"].to_numpy(), times, side="right") - 1
    valid = indices >= 0
    result[valid] = np.asarray(heights)[indices[valid]]
    return result


CAP_MAX_AGE_S = 0.5


def _cap_at(run: pathlib.Path, times: np.ndarray):
    """ft 시각마다 그 전 마지막 Cap 프레임. @return ({열: 값}, 나이 [s]) 또는 (None, None)."""
    import pandas as pd

    path = run / "cap.csv"
    if not path.exists():
        return None, None
    try:
        cap = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None, None
    chan = [c for c in cap.columns if len(c) == 3 and c[0] == "c" and c[1:].isdigit()]
    cap = cap.dropna(subset=["t"]).sort_values("t", kind="stable")
    if cap.empty or not chan:
        return None, None
    tc = cap["t"].to_numpy(float)
    i = np.searchsorted(tc, times, side="right") - 1
    j = np.clip(i, 0, None)
    age = times - tc[j]
    ok = (i >= 0) & (age <= CAP_MAX_AGE_S)
    cols = {c: np.where(ok, cap[c].to_numpy(float)[j], np.nan) for c in chan}
    return cols, np.where(ok, age, np.nan)


def make_synced(run_dir, rft_latency_s: Optional[float] = None, out_name: str = "sync.csv") -> dict:
    """ft + robot + 접촉 이벤트 + Cap → sync.csv. RFT 시각의 위치, 센서 기준 깊이 [mm], 그때의 탁셀 값."""
    import pandas as pd
    from scipy.spatial.transform import Rotation, Slerp

    run = pathlib.Path(run_dir)
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    if rft_latency_s is None:
        rft_latency_s = float(meta.get("sync", {}).get("rft_latency_s", 0.0))
    ft = pd.read_csv(run / "ft.csv")
    rb = pd.read_csv(run / "robot.csv")
    tcol = "t_sync" if "t_sync" in rb and rb["t_sync"].notna().any() else "t"
    rb = rb.dropna(subset=[tcol]).sort_values(tcol).drop_duplicates(tcol)
    out = ft.copy()
    out["t"] = ft["t"] - rft_latency_s
    depth_cols = ["indent_depth_mm", "contact_height_mm", "contact_depth_mm"]
    for column in depth_cols:
        out[column] = np.nan
    stats = {"rows": int(len(out)), "robot_rows": int(len(rb)), "time_column": tcol, "rft_latency_s": rft_latency_s,
             "rows_with_depth": 0, "rows_with_contact_depth": 0}
    if len(rb) < 2 or not len(out):
        out.to_csv(run / out_name, index=False)
        return stats

    tr = rb[tcol].to_numpy()
    t = out["t"].to_numpy()
    inside = (t >= tr[0]) & (t <= tr[-1])
    for c in ("x", "y", "z", "vx", "vy", "vz"):
        v = np.interp(t, tr, rb[c].to_numpy())
        out[c] = np.where(inside, v, np.nan)
    rots = Rotation.from_rotvec(rb[["rx", "ry", "rz"]].to_numpy())
    rv = np.full((len(t), 3), np.nan)
    if inside.any():
        slerp = Slerp(tr, rots)
        rv_in = slerp(t[inside]).as_rotvec()
        # 로그와 같은 표현이 되게: 같은 회전의 두 표현(θ·a, (θ−2π)·a) 중 바로 앞 로봇 샘플에 가까운 쪽
        idx = np.clip(np.searchsorted(tr, t[inside]) - 1, 0, len(tr) - 1)
        ref = rb[["rx", "ry", "rz"]].to_numpy()[idx]
        ang = np.linalg.norm(rv_in, axis=1, keepdims=True)
        alt = rv_in * (1.0 - 2.0 * np.pi / np.where(ang > 1e-9, ang, np.inf))
        use_alt = np.linalg.norm(alt - ref, axis=1) < np.linalg.norm(rv_in - ref, axis=1)
        rv[inside] = np.where(use_alt[:, None], alt, rv_in)
    out["rx"], out["ry"], out["rz"] = rv[:, 0], rv[:, 1], rv[:, 2]
    k = np.clip(np.searchsorted(tr, t), 1, len(tr) - 1)
    gap = np.minimum(np.abs(t - tr[k - 1]), np.abs(tr[k] - t))
    out["robot_gap_ms"] = np.where(inside, gap * 1e3, np.nan)

    T = meta.get("frame_T")
    if T is not None:                               # 센서 좌표 (탁셀 1 중심 원점, mm)
        T = np.asarray(T, float)
        G = meta.get("grid_map")
        if G is not None:                           # 기록한 세 점을 꼭 지나는 보간 (frames.grid_map), robot.csv와 같은 값
            G = np.asarray(G, float)
            s = np.linalg.solve(G[:3, :3], (out[["x", "y", "z"]].to_numpy() - G[:3, 3]).T).T
            out["su"], out["sv"], out["sh"] = s[:, 0], s[:, 1], s[:, 2]
        else:
            d = (out[["x", "y", "z"]].to_numpy() - T[:3, 3]) * 1e3
            out["su"], out["sv"], out["sh"] = d @ T[:3, 0], d @ T[:3, 1], d @ T[:3, 2]
        out["indent_depth_mm"] = np.maximum(0.0, -out["sh"])
        contact_heights = _contact_heights(run, t)
        out["contact_height_mm"] = np.where(inside, contact_heights, np.nan)
        out["contact_depth_mm"] = np.maximum(0.0, out["contact_height_mm"] - out["sh"])
    cap_cols, cap_age = _cap_at(run, t)
    cap_names = []
    if cap_cols is not None:
        for c, v in cap_cols.items():
            good = v[np.isfinite(v)]
            whole = len(good) and np.all(good == np.round(good))
            out[c] = pd.Series(v, index=out.index).astype("Int64") if whole else v   # 실제 센서 raw는 정수 그대로 (%.7g로 자르지 않게)
        out["cap_age_ms"] = cap_age * 1e3
        cap_names = list(cap_cols) + ["cap_age_ms"]
        stats["rows_with_cap"] = int(np.isfinite(cap_age).sum())
    cols = ["t", "fx", "fy", "fz", "tx", "ty", "tz", "overload"] + (["zeroing"] if "zeroing" in out else []) + ["taxel", "phase",
            "x", "y", "z", "rx", "ry", "rz", "vx", "vy", "vz"] + (["su", "sv", "sh"] if T is not None else []) + \
           depth_cols + ["robot_gap_ms"] + cap_names
    out = out[cols].copy()
    out["t"] = out["t"].map("{:.6f}".format)        # 시각은 µs까지 (%.7g로는 1 ms 단위로 잘린다)
    out.to_csv(run / out_name, index=False, float_format="%.7g")
    dt = np.diff(tr)
    stats.update(robot_rate_hz=round(1.0 / float(np.median(dt)), 1), robot_gap_max_ms=round(float(np.nanmax(out["robot_gap_ms"])), 3),
                 rows_with_pose=int(inside.sum()), rows_with_depth=int(out["indent_depth_mm"].notna().sum()),
                 rows_with_contact_depth=int(out["contact_depth_mm"].notna().sum()))
    return stats
