"""오른쪽 'Robot & limits' 패널: 움직이는 로봇(3D, 또는 위 · 옆에서 본 2D)과 지금 걸려 있는 안전 한계.

3D는 UR5e 메시(gui.robot3d, core.ur_mjcf), 2D와 압자 · TCP는 관절 값의 순기구학(core.ur_kin)으로 그린다. 실제 UR은 RTDE 관절 값을 쓰고, 관절 값을 주지 않는
가짜 로봇은 TCP 자세에서 역기구학으로 구한 값을 쓴다 (그림용).
로봇 자체 안전 설정(안전 평면 등)은 RTDE로 읽을 수 없어서, 'Scan robot boundary'가 격자의 자세마다
isPoseWithinSafetyLimits를 물어 허용 영역을 칠한다 (로봇은 움직이지 않음).
"""

from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt
from PySide6.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel, QScrollArea, QSplitter, QStackedWidget,
                               QVBoxLayout, QWidget)

from core import frames, ur_kin
from gui import robot3d, theme
from gui.theme import C

ROBOT_MODE = {-1: "No controller", 0: "Disconnected", 1: "Confirm safety", 2: "Booting", 3: "Power off",
              4: "Power on", 5: "Idle", 6: "Backdrive", 7: "Running", 8: "Updating firmware"}
SAFETY_MODE = {1: "Normal", 2: "Reduced", 3: "Protective stop", 4: "Recovery", 5: "Safeguard stop",
               6: "System e-stop", 7: "Robot e-stop", 8: "Violation", 9: "Fault", 10: "Validate joint ID",
               11: "Undefined", 12: "Auto-mode safeguard stop", 13: "3-position enabling stop"}
WHOLE, CLOSE = 0, 1
VIEW3D, VIEW2D = 0, 1


def _scroll(inner: QWidget) -> QScrollArea:
    return theme.FitScroll(inner)


def _rgba(hex_color: str, alpha: int):
    c = pg.mkColor(hex_color)
    return (c.red(), c.green(), c.blue(), alpha)


class RobotPanel(QWidget):
    def __init__(self, info: dict, mock: bool, on_scan: Callable[[], None]):
        super().__init__()
        self.mock = mock
        self.tcp = list(info.get("tcp") or [0, 0, 0.115, 0, 0, 0])
        self.model = info.get("ur_model") or "UR5e"
        self.motion = dict(info.get("motion") or {})
        self.press_sign = float(info.get("press_sign", -1.0))
        self._q = None                       # 마지막 관절 값 (역기구학 시작점)
        self._q_pose = None
        self._mode = WHOLE
        self._scan = None
        self._tcp_now = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 10, 4, 4)
        # 위: 로봇 그림, 아래: 한계 표 (스크롤). 가운데 막대를 끌어 나눔을 바꾼다
        self.split = QSplitter(Qt.Vertical)
        self.split.setChildrenCollapsible(False)
        lay.addWidget(self.split)

        seg, self.grp_view, _ = theme.segmented(["Whole", "Close-up"])
        self.grp_view.idClicked.connect(self.set_view)
        seg_dim, self.grp_dim, btn_dim = theme.segmented(["3D", "2D"])
        self.grp_dim.idClicked.connect(self.set_dim)
        hdr = QWidget()
        h = QHBoxLayout(hdr)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(8)
        h.addWidget(seg)
        h.addWidget(seg_dim)
        c, v = theme.card("Robot", hdr)
        self.stack = QStackedWidget()
        self.view3d = None
        if robot3d.available(self.model):
            try:
                self.view3d = robot3d.Robot3D()
            except Exception as e:                   # 메시 · OpenGL 문제면 2D로
                print(f"3D robot view disabled: {e!r}", flush=True)
        self.stack.addWidget(self.view3d.widget if self.view3d else
                             theme.label("3D view is not available here (needs OpenGL and assets/ur5e).", "hint",
                                         wrap=True))
        w2 = QWidget()
        l2 = QVBoxLayout(w2)
        l2.setContentsMargins(0, 0, 0, 0)
        self.pw_top, self.it_top = self._view("Top · x–y", "y")
        self.pw_side, self.it_side = self._view("Side · x–z", "z")
        l2.addWidget(self.pw_top, 1)
        l2.addWidget(self.pw_side, 1)
        self.stack.addWidget(w2)
        self.stack.setMinimumHeight(200)
        v.addWidget(self.stack, 1)
        btn_dim[VIEW3D].setEnabled(self.view3d is not None)
        self.grp_dim.button(VIEW3D if self.view3d else VIEW2D).setChecked(True)
        self.stack.setCurrentIndex(VIEW3D if self.view3d else VIEW2D)
        self.lbl_q = theme.label("", "hint", wrap=True)
        v.addWidget(self.lbl_q)
        self.btn_scan = theme.button("Scan robot boundary",
                                     tip="Ask the robot which tool positions its own safety settings allow. "
                                         "The robot does not move.")
        self.btn_scan.clicked.connect(on_scan)
        v.addWidget(self.btn_scan)
        self.lbl_scan = theme.elided("Not scanned yet", "hint")
        self.lbl_scan.setToolTip("Asks the robot, on a 60 mm grid, where its own safety settings allow the tool "
                                 "(at the current tool angle): a horizontal slice at the tool height and a vertical "
                                 "slice at the tool's y. 3D shows the edge of the allowed area as red dots; 2D colours "
                                 "every cell (green = allowed, red = blocked or out of reach). Takes a few seconds; the "
                                 "robot does not move.")
        self.btn_scan.setToolTip(self.lbl_scan.toolTip())
        v.addWidget(self.lbl_scan)
        self.split.addWidget(c)

        c, v = theme.card("Safety limits", theme.label("now  /  limit", "hint"))
        g = QGridLayout()
        g.setVerticalSpacing(4)
        g.setHorizontalSpacing(8)
        self.rows = {}
        r = 0
        for section, keys in [
                ("Load cell — stops the robot", [("force", "Press force"), ("warn", "Warning at"),
                                                ("lat", "Lateral force"), ("torque", "Torque"),
                                                ("rate", "Rise rate"), ("depth", "Depth"),
                                                ("gap", "Data gap"), ("ovl", "Overload"),
                                                ("idle", "Idle watch")]),
                ("Motion", [("press", "Run press"), ("release", "Release height"), ("contact", "Contact"), ("descent", "Max descent"),
                            ("vpress", "Pressing speed"), ("vtravel", "Travel speed")]),
                ("Robot controller", [("rmode", "Robot mode"), ("smode", "Safety mode"),
                                      ("speed", "Speed slider"), ("script", "Control script")])]:
            t = QLabel(section.upper())
            t.setObjectName("cardTitle")
            g.addWidget(t, r, 0, 1, 3)
            r += 1
            for key, text in keys:
                k = theme.elided(text, "kvKey")             # 패널이 좁으면 '…'로 줄여 칸이 깨지지 않게
                now, lim = theme.label("–", "kvVal"), theme.elided("–", "kvVal")
                now.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                lim.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                g.addWidget(k, r, 0)
                g.addWidget(now, r, 1)
                g.addWidget(lim, r, 2)
                self.rows[key] = (now, lim)
                r += 1
        g.setColumnStretch(0, 1)
        v.addLayout(g)
        v.addWidget(theme.label("Robot safety planes and joint limits are set on the pendant (Installation → "
                                "Safety). Scan robot boundary shows where they block the tool.", "hint", wrap=True))
        self.split.addWidget(_scroll(c))
        self.split.setStretchFactor(0, 1)                 # 처음 나눔: 로봇 : 한계 표 = 1 : 1 (가운데 막대로 바꿈)
        self.split.setStretchFactor(1, 1)
        self.grp_view.button(WHOLE).setChecked(True)
        self.set_view(WHOLE)

    # ── 그림 ────────────────────────────────────────────────────
    def _view(self, title: str, vert: str):
        pw = pg.PlotWidget()
        pi = theme.plot_style(pw, vert, "m")
        pi.setLabel("bottom", "x", units="m", **{"color": C["muted"], "font-size": "9pt"})
        pi.setTitle(title, color=C["muted"], size="9pt")
        pi.getAxis("left").setWidth(44)
        pw.setAspectLocked(True)
        pw.setMinimumHeight(100)
        it = {"scan": pg.ImageItem()}
        pw.addItem(it["scan"])
        if vert == "y":
            circle = np.linspace(0, 2 * math.pi, 120)
            pw.plot(0.85 * np.cos(circle), 0.85 * np.sin(circle), pen=pg.mkPen(C["faint"], width=1, style=Qt.DashLine))
        else:
            pw.addItem(pg.InfiniteLine(0.0, angle=0, pen=pg.mkPen(C["border_strong"], width=1)))   # 베이스 바닥 z = 0
        it["base"] = pw.plot([0], [0], pen=None, symbol="s", symbolSize=14, symbolBrush=C["text2"], symbolPen=None)
        it["arm"] = pw.plot(pen=pg.mkPen(C["text2"], width=6, cap=Qt.RoundCap), symbol="o", symbolSize=9,
                            symbolBrush=C["accent"], symbolPen=pg.mkPen(C["card"], width=1.5))
        it["tool"] = pw.plot(pen=pg.mkPen(C["warn_fill"], width=4, cap=Qt.RoundCap))
        it["tcp"] = pw.plot(pen=None, symbol="+", symbolSize=14, symbolPen=pg.mkPen(C["danger"], width=2))
        it["taxels"] = pw.plot(pen=None, symbol="o", symbolSize=5, symbolBrush=C["series_cap"], symbolPen=None)
        return pw, it

    def set_dim(self, which: int):
        self.stack.setCurrentIndex(which)

    def set_view(self, mode: int):
        self._mode = mode
        if self.view3d:
            self.view3d.set_mode(mode == CLOSE, self._tcp_now)
        if mode == WHOLE:
            self.pw_top.setRange(xRange=(-1.0, 1.0), yRange=(-1.0, 1.0), padding=0)
            self.pw_side.setRange(xRange=(-1.0, 1.0), yRange=(-0.7, 1.2), padding=0)

    def set_scan(self, res: dict):
        """scan_boundary 결과를 그림에 칠한다 (2D 두 그림과 3D 점)."""
        self._scan = res
        if self.view3d:
            self.view3d.set_scan(res)
        xs, zs, step = np.array(res["xs"]), np.array(res["zs"]), float(res["step"])
        reach, shoulder = res.get("reach", 0.95), res.get("shoulder", 0.16)
        ok_c, bad_c = _rgba(C["ok"], 70), _rgba(C["danger"], 60)
        for item, grid, ys, near in ((self.it_top["scan"], res["top"], xs, lambda x, y: math.hypot(x, y) <= reach),
                                     (self.it_side["scan"], res["side"], zs,
                                      lambda x, z: math.hypot(x, z - shoulder) <= reach)):
            a = np.array(grid)
            img = np.zeros((len(xs), len(ys), 4), np.ubyte)
            for i, x in enumerate(xs):
                for j, y in enumerate(ys):
                    if near(x, y):
                        img[i, j] = ok_c if a[i, j] else bad_c
            item.setImage(img, autoLevels=False)
            item.setRect(QRectF(xs[0] - step / 2, ys[0] - step / 2, step * len(xs), step * len(ys)))
        self.lbl_scan.setText(f"Scanned z {res['z0'] * 1e3:.0f} mm · y {res['y0'] * 1e3:.0f} mm · {step * 1e3:.0f} mm grid "
                              "— 3D: red = edge of allowed area · 2D: green allowed, red blocked")

    def _joints(self, rig) -> Optional[np.ndarray]:
        q = rig.extra.get("q") if rig.extra else None
        if q is not None:
            self._q = np.array(q)
            return self._q
        if rig.pose is None:
            return None
        pose = np.array(rig.pose)
        if self._q is not None and self._q_pose is not None and np.abs(pose - self._q_pose).max() < 1e-5:
            return self._q
        q = ur_kin.ik_near(pose, self.tcp, self._q, self.model)
        if q is None and self._q is not None:
            q = ur_kin.ik_near(pose, self.tcp, None, self.model)
        if q is not None:
            self._q, self._q_pose = q, pose
        return self._q

    def refresh(self, rig, limits: dict, watch_idle: bool, search_mm: float, teach_points, T=None,
                press_mm: Optional[float] = None, release_mm: float = 1.0):
        """press_mm: 접촉 탐색을 끈 측정의 누르는 깊이 [mm]. None = 접촉 탐색 · 힘 단계."""
        q = self._joints(rig)
        if rig.pose is not None:
            self._tcp_now = list(rig.pose[:3])
        show3d = self.view3d is not None and self.stack.currentIndex() == VIEW3D
        if q is not None and show3d:
            pts = ur_kin.joint_points(q, self.tcp, self.model)
            self.view3d.update(q, pts[-2], np.array(rig.pose[:3]) if rig.pose is not None else pts[-1], teach_points)
        if q is not None and not show3d:
            pts = ur_kin.joint_points(q, self.tcp, self.model)
            arm, tool = pts[:-1], pts[-2:]
            for it, (a, b) in ((self.it_top, (0, 1)), (self.it_side, (0, 2))):
                it["arm"].setData(arm[:, a], arm[:, b])
                if math.hypot(*(tool[1, [a, b]] - tool[0, [a, b]])) > 5e-4:
                    it["tool"].setData(tool[:, a], tool[:, b])
                else:                                       # 툴이 그 방향으로 거의 점이면 그리지 않는다 (길이 0 선이 화면 끝까지 그려짐)
                    it["tool"].setData([], [])
        if q is not None:
            src = "robot (RTDE)" if rig.extra.get("q") is not None else "estimated from the tool pose (simulation)"
            self.lbl_q.setText("Joints  " + "  ".join(f"{math.degrees(x):.1f}°" for x in q) + f"  ·  {src}")
        if rig.pose is not None:
            p = rig.pose
            self.it_top["tcp"].setData([p[0]], [p[1]])
            self.it_side["tcp"].setData([p[0]], [p[2]])
            if self._mode == CLOSE:
                h = 0.035
                self.pw_top.setRange(xRange=(p[0] - h, p[0] + h), yRange=(p[1] - h, p[1] + h), padding=0)
                self.pw_side.setRange(xRange=(p[0] - h, p[0] + h), yRange=(p[2] - h * 0.6, p[2] + h * 1.4), padding=0)
        if teach_points is not None:
            c = np.array(list(frames.taxel_points(*teach_points).values()))
            self.it_top["taxels"].setData(c[:, 0], c[:, 1])
            self.it_side["taxels"].setData(c[:, 0], c[:, 2])
        self._limits(rig, limits, watch_idle, search_mm, press_mm, release_mm)

    # ── 한계 표 ──────────────────────────────────────────────────
    def _set(self, key: str, now: str, lim: str, level: str = ""):
        a, b = self.rows[key]
        a.setText(now)
        b.setText(lim)
        color = {"bad": C["danger"], "warn": C["warn"], "ok": C["ok"]}.get(level, C["text"])
        shown, other = (a, b) if now else (b, a)       # 지금 값이 없는 줄(설정 · 상태)은 오른쪽 칸에 색
        shown.setStyleSheet(f"color: {color};")
        other.setStyleSheet("")

    @staticmethod
    def _level(frac: float, warn: float = 0.8) -> str:
        return "bad" if frac >= 1.0 else "warn" if frac >= warn else ""

    def _limits(self, rig, lim: dict, watch_idle: bool, search_mm: float, press_mm: Optional[float] = None,
                release_mm: float = 1.0):
        ex = rig.extra or {}
        ft = ex.get("ft6")
        wf = float(lim["warn_frac"])
        if ft:
            f = self.press_sign * ft[2]
            lat, tq = math.hypot(ft[0], ft[1]), max(abs(ft[3]), abs(ft[4]))
            self._set("force", f"{f:+.2f} N", f"{lim['f_stop']:.2f} N", self._level(f / lim["f_stop"], wf))
            self._set("lat", f"{lat:.2f} N", f"{lim['f_lat']:.2f} N", self._level(lat / lim["f_lat"], wf))
            self._set("torque", f"{tq:.3f} N·m", f"{lim['t_max']:.3f} N·m", self._level(tq / lim["t_max"], wf))
        else:
            self._set("force", "–", f"{lim['f_stop']:.2f} N")
            self._set("lat", "–", f"{lim['f_lat']:.2f} N")
            self._set("torque", "–", f"{lim['t_max']:.3f} N·m")
        self._set("warn", "", f"{wf * 100:.0f} % = {wf * lim['f_stop']:.2f} N")
        self._set("rate", "", f"{lim['dfdt_max']:.0f} N/s")
        self._set("depth", "", f"{lim['d_max'] * 1e3:.2f} mm")
        age = ex.get("rx_age")
        if age is None:
            self._set("gap", "–", f"{lim['stale_s'] * 1e3:.0f} ms")
        else:
            self._set("gap", f"{age * 1e3:.0f} ms", f"{lim['stale_s'] * 1e3:.0f} ms",
                      self._level(age / lim["stale_s"], 0.5))
        ov = ex.get("overload")
        self._set("ovl", "–" if ov is None else f"0x{ov:02X}", f"mask 0x{int(lim['overload_mask']):02X}",
                  "bad" if ov and ov & int(lim["overload_mask"]) else "")
        self._set("idle", "", "on" if watch_idle else "off", "" if watch_idle else "warn")
        m = self.motion
        if m:
            self._set("contact", "", f"{m.get('f_contact', 0):.2f} N for {m.get('contact_hold_s', 0) * 1e3:.0f} ms")
            self._set("vpress", "", f"≤ {m.get('v_force_max', 0) * 1e3:.1f} mm/s")
            self._set("vtravel", "", f"{m.get('v_travel', 0) * 1e3:.0f} mm/s")
        self._set("descent", "", "no limit" if search_mm <= 0 else f"{search_mm:.1f} mm")
        if press_mm is None:
            self._set("press", "", "contact search → force steps")
            self._set("release", "", "force release")
        else:
            self._set("press", "", f"to {press_mm:.2f} mm depth, no search", "warn")
            self._set("release", "", f"{release_mm:.2f} mm above surface")
        st = ex.get("robot") or {}
        rm, sm, sp, prog = st.get("robot_mode"), st.get("safety_mode"), st.get("speed_scaling"), st.get("program")
        self._set("rmode", "", "–" if rm is None else ROBOT_MODE.get(int(rm), str(rm)),
                  "" if rm is None else "ok" if int(rm) == 7 else "warn")
        if sm is None:
            sm_text = "stopped" if st.get("protective") or st.get("estop") else "–" if not st else "normal"
            self._set("smode", "", sm_text, "bad" if sm_text == "stopped" else "")
        else:
            self._set("smode", "", SAFETY_MODE.get(int(sm), str(sm)),
                      "ok" if int(sm) == 1 else "warn" if int(sm) == 2 else "bad")
        self._set("speed", "", "–" if sp is None else f"{sp * 100:.0f} %", "" if sp is None or sp > 0.99 else "warn")
        self._set("script", "", "–" if prog is None else "running" if prog else "stopped",
                  "" if prog is None else "ok" if prog else "warn")
