"""'Robot & limits' 패널의 3D 그림: UR5e 메시(core.ur_mjcf)를 관절 값으로 움직이고, 압자 · 센서 · 경계 스캔을 같이 그린다.

pyqtgraph.opengl(PyOpenGL)을 쓴다. 왼쪽 끌기 = 돌리기, 휠 = 확대, 가운데 끌기 = 옮기기.
OpenGL을 쓸 수 없으면(가상 화면, 시험) available()이 False이고 패널은 2D 그림만 보인다.
"""

from __future__ import annotations

import math
import os
from typing import Optional, Sequence

import numpy as np
import pyqtgraph as pg
from PySide6.QtGui import QColor, QGuiApplication, QMatrix4x4, QVector3D

from gui.theme import C


def available(model: str = "UR5e") -> bool:
    if os.environ.get("CAPCHAR_NO_3D") or model != "UR5e":
        return False
    if QGuiApplication.platformName() in ("offscreen", "minimal"):
        return False
    try:
        import OpenGL.GL  # noqa: F401
        import pyqtgraph.opengl  # noqa: F401
        from core.ur_mjcf import MODEL_DIR
        return (MODEL_DIR / "ur5e.xml").exists()
    except Exception:
        return False


HEADLIGHT = "capchar_headlight"


def _headlight_shader():
    """카메라 쪽을 향한 면이 밝은 조명 (pyqtgraph 'shaded'는 빛이 한 방향에 고정이라 등진 면이 20 %로 어둡다).
    법선 방향이 메시마다 섞여 있어도 되게 abs를 쓴다. 위쪽에서 오는 약한 빛을 더해 입체감을 준다."""
    from pyqtgraph.opengl import shaders
    if HEADLIGHT not in shaders.ShaderProgram.names:
        shaders.ShaderProgram(HEADLIGHT, [
            shaders.VertexShader("""
                varying vec3 normal;
                void main() {
                    normal = normalize(gl_NormalMatrix * gl_Normal);
                    gl_FrontColor = gl_Color;
                    gl_BackColor = gl_Color;
                    gl_Position = ftransform();
                }
            """),
            shaders.FragmentShader("""
                varying vec3 normal;
                void main() {
                    float k = 0.38 + 0.62 * abs(normal.z);
                    k += 0.18 * max(dot(normal, normalize(vec3(-0.3, 0.8, 0.5))), 0.0);
                    gl_FragColor = vec4(min(gl_Color.rgb * k, 1.0), gl_Color.a);
                }
            """),
        ])
    return HEADLIGHT


def _rgba(hex_color: str, a: float = 1.0):
    c = QColor(hex_color)
    return (c.redF(), c.greenF(), c.blueF(), a)


def _matrix(T: np.ndarray) -> QMatrix4x4:
    return QMatrix4x4(*[float(x) for x in T.reshape(-1)])     # 행 우선


class Robot3D:
    def __init__(self):
        import pyqtgraph.opengl as gl
        from core.ur_mjcf import URModel
        self.gl = gl
        self.model = URModel()
        w = self.widget = gl.GLViewWidget()
        w.setBackgroundColor(C["card"])
        w.setMinimumHeight(200)
        w.setToolTip("Drag to rotate · wheel to zoom · middle-drag to pan")

        # 선 · 점의 기본 혼합은 'additive'라 흰 바탕에서 보이지 않는다 → 모두 opaque로 그린다.
        # 선 안티에일리어싱은 프레임버퍼 알파를 1보다 작게 남겨 Qt가 창에 합칠 때 색이 깨지므로(검정 · 노랑 얼룩) 끈다.
        OP = "opaque"
        grid = gl.GLGridItem(color=QColor(C["border_strong"]), antialias=False, glOptions=OP)   # 바닥 z = 0, 10 cm 칸
        grid.setSize(2.0, 2.0)
        grid.setSpacing(0.1, 0.1)
        w.addItem(grid)
        for axis, color, name in ((0, C["danger"], "X"), (1, C["ok"], "Y"), (2, C["accent"], "Z")):
            end = np.zeros(3)
            end[axis] = 0.2
            w.addItem(gl.GLLinePlotItem(pos=np.array([np.zeros(3), end]), color=_rgba(color), width=3, antialias=False,
                                        glOptions=OP))
            w.addItem(gl.GLTextItem(pos=end * 1.12, text=name, color=QColor(color)))

        self.meshes = []
        shader = _headlight_shader()
        for g in self.model.geoms:
            r, gr, b, a = g.rgba                       # 모델의 검정(0.03)은 화면에서 구분이 안 돼 조금 밝힌다
            color = (0.12 + 0.88 * r, 0.12 + 0.88 * gr, 0.12 + 0.88 * b, a)
            it = gl.GLMeshItem(meshdata=gl.MeshData(vertexes=g.verts, faces=g.faces), color=color,
                               shader=shader, smooth=False, drawEdges=False)
            w.addItem(it)
            self.meshes.append((g.body, it))

        # 반투명은 창 바탕과 섞여 색이 바뀌므로 불투명 점만 쓴다
        self.scan = gl.GLScatterPlotItem(pos=np.zeros((1, 3)), size=0.0, color=_rgba(C["danger"]), pxMode=True,
                                         glOptions=OP)
        w.addItem(self.scan)
        self.pad = gl.GLLinePlotItem(color=_rgba(C["series_cap"]), width=2, antialias=False, mode="line_strip",
                                     glOptions=OP)
        self.taxels = gl.GLScatterPlotItem(pos=np.zeros((1, 3)), size=0.0, color=_rgba(C["series_cap"]), pxMode=True,
                                           glOptions=OP)
        self.tool = gl.GLLinePlotItem(color=_rgba(C["warn_fill"]), width=6, antialias=False, glOptions=OP)
        self.tcp = gl.GLScatterPlotItem(pos=np.zeros((1, 3)), size=0.0, color=_rgba(C["danger"]), pxMode=True,
                                        glOptions=OP)
        for it in (self.pad, self.taxels, self.tool, self.tcp):
            w.addItem(it)
        self._taught = None
        self._close = False
        self._aimed = False

    # ── 카메라 ─────────────────────────────────────────────────
    def set_mode(self, close: bool, tcp: Optional[Sequence[float]] = None):
        self._close = close
        if close and tcp is not None:
            self.widget.setCameraPosition(pos=self._near(tcp), distance=0.24)
        elif not close:
            self.widget.setCameraPosition(pos=self._mid(tcp), distance=1.05)

    @staticmethod
    def _near(tcp) -> QVector3D:
        """확대: 압자 끝보다 40 mm 위 (끝 · 압자 · 플랜지가 같이 보이게)."""
        return QVector3D(float(tcp[0]), float(tcp[1]), float(tcp[2]) + 0.04)

    @staticmethod
    def _mid(tcp) -> QVector3D:
        """베이스와 압자 끝 사이 (로봇 전체가 화면 가운데에 오게)."""
        if tcp is None:
            return QVector3D(0.0, 0.0, 0.3)
        return QVector3D(0.5 * float(tcp[0]), 0.5 * float(tcp[1]), 0.3)

    def _aim(self, tcp):
        """처음 한 번: 팔이 옆으로 보이게 (TCP 방향에서 60° 돌아선 곳에서 비스듬히)."""
        az = math.degrees(math.atan2(tcp[1], tcp[0])) - 60.0
        self.widget.setCameraPosition(pos=self._mid(tcp), distance=1.05, elevation=24.0, azimuth=az)
        self._aimed = True

    # ── 그림 ────────────────────────────────────────────────────
    def update(self, q, flange: np.ndarray, tcp: np.ndarray, teach_points=None):
        if not self._aimed:
            self._aim(tcp)
        if q is not None:
            B = self.model.fk(q)
            for body, it in self.meshes:
                it.setTransform(_matrix(B[body]))
        self.tool.setData(pos=np.array([flange, tcp]))
        self.tcp.setData(pos=np.array([tcp]), size=11.0)
        if teach_points is not None and self._taught is not teach_points:
            self._taught = teach_points
            from core import frames
            p1, p2, p3 = (np.asarray(p) for p in teach_points)
            c = np.array(list(frames.taxel_points(p1, p2, p3).values()))
            ex, ey = (p2 - p1) / 3.0, (p3 - p1) / 3.0
            o = p1 - 0.5 * (ex + ey)
            self.pad.setData(pos=np.array([o, o + 4 * ex, o + 4 * (ex + ey), o + 4 * ey, o]))
            self.taxels.setData(pos=c, size=7.0)
        if self._close:
            self.widget.opts["center"] = self._near(tcp)
        self.widget.update()

    def set_scan(self, res: dict):
        """막힌 칸 중 허용 칸과 맞닿은 것만 빨간 점으로 (허용 영역의 가장자리). 칸 전체는 2D 그림에 칠한다."""
        xs, zs = np.array(res["xs"]), np.array(res["zs"])
        pts = []
        for grid, place in ((np.array(res["top"], bool), lambda i, j: (xs[i], xs[j], res["z0"])),
                            (np.array(res["side"], bool), lambda i, j: (xs[i], res["y0"], zs[j]))):
            near = np.zeros_like(grid)
            near[1:, :] |= grid[:-1, :]
            near[:-1, :] |= grid[1:, :]
            near[:, 1:] |= grid[:, :-1]
            near[:, :-1] |= grid[:, 1:]
            pts += [place(i, j) for i, j in zip(*np.nonzero(near & ~grid))]
        self.scan.setData(pos=np.array(pts) if pts else np.zeros((1, 3)), size=6.0 if pts else 0.0)
        self.widget.update()
