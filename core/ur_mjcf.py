"""3D 화면용 UR5e 모델: MuJoCo Menagerie의 ur5e.xml(MJCF)과 OBJ 메시를 읽어 관절 값으로 링크 자세를 계산한다.

모델 출처: https://github.com/google-deepmind/mujoco_menagerie/tree/main/universal_robots_ur5e
(BSD-3-Clause, ROS-Industrial ur_e_description에서 변환) → assets/ur5e/ 에 받아 둠 (2026-10-26).
이 모델의 world 좌표는 UR 제어기의 Base 좌표와 같다: 실제 관절 값으로 계산한 플랜지 위치가
core.ur_kin(실제 장비로 맞춘 DH)과 1 mm 안에서 같음 (tests/test_ur_kin.py).

메시는 처음 한 번 읽어 1.5 mm 격자로 꼭짓점을 합친 뒤(약 12만 → 6만 삼각형) cache.npz에 저장한다.
"""

from __future__ import annotations

import pathlib
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

MODEL_DIR = pathlib.Path(__file__).resolve().parents[1] / "assets" / "ur5e"
CACHE_VERSION = 1


@dataclass
class Body:
    name: str
    parent: Optional[str]
    T: np.ndarray                         # 부모 → 이 몸체 (pos, quat)
    axis: Optional[np.ndarray] = None     # 관절 축 (몸체 좌표), 없으면 고정
    geoms: List[int] = field(default_factory=list)


@dataclass
class Geom:
    body: str
    mesh: str
    rgba: tuple
    verts: np.ndarray                     # (N, 3) float32, 몸체 좌표 [m]
    faces: np.ndarray                     # (M, 3) int32


def _f(s: Optional[str]):
    return [float(v) for v in s.split()] if s else None


def _pose(pos=None, quat=None) -> np.ndarray:
    T = np.eye(4)
    if pos is not None:
        T[:3, 3] = pos
    if quat is not None:
        w, x, y, z = quat
        T[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
    return T


def _load_obj(path: pathlib.Path):
    vs, fs = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith("v "):
                vs.append(line[2:])
            elif line.startswith("f "):
                fs.append(line[2:])
    V = np.array(" ".join(vs).split(), float).reshape(-1, 3)
    F = np.array([t.split("/")[0] for t in " ".join(fs).split()], int).reshape(-1, 3) - 1
    return V, F


def _simplify(V: np.ndarray, F: np.ndarray, cell: float):
    """cell 격자 안의 꼭짓점을 하나로 합치고 찌그러진 · 겹친 삼각형을 뺀다 (면 방향은 그대로)."""
    key = np.round(V / cell).astype(np.int64)
    uk, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    Vn = np.zeros((len(uk), 3))
    np.add.at(Vn, inv, V)
    Vn /= np.bincount(inv)[:, None]
    Fn = inv[F]
    Fn = Fn[(Fn[:, 0] != Fn[:, 1]) & (Fn[:, 1] != Fn[:, 2]) & (Fn[:, 0] != Fn[:, 2])]
    _, first = np.unique(np.sort(Fn, axis=1), axis=0, return_index=True)
    return Vn.astype(np.float32), Fn[np.sort(first)].astype(np.int32)


class URModel:
    """ur5e.xml의 몸체 나무 · 관절 축 · 메시. fk(q)는 몸체 이름 → 4×4 (Base 좌표)."""

    def __init__(self, model_dir: pathlib.Path = MODEL_DIR, cell: float = 0.0015):
        self.dir = pathlib.Path(model_dir)
        root = ET.parse(self.dir / "ur5e.xml").getroot()
        mats = {m.get("name"): tuple(_f(m.get("rgba"))) for m in root.iter("material") if m.get("rgba")}
        mesh_dir = self.dir / (root.find("compiler").get("meshdir") or "")
        self.bodies: Dict[str, Body] = {}
        self.order: List[str] = []          # 부모가 먼저
        self.joints: List[str] = []         # 관절이 있는 몸체 (q 순서)
        self.geoms: List[Geom] = []
        specs = []

        def walk(el, parent):
            j = el.find("joint")
            b = Body(el.get("name"), parent, _pose(_f(el.get("pos")), _f(el.get("quat"))),
                     None if j is None else np.array(_f(j.get("axis")) or [0.0, 1.0, 0.0]))
            self.bodies[b.name] = b
            self.order.append(b.name)
            if j is not None:
                self.joints.append(b.name)
            for g in el.findall("geom"):
                if g.get("mesh"):
                    specs.append((b.name, g.get("mesh"), mats.get(g.get("material"), (0.7, 0.7, 0.7, 1.0))))
            for c in el.findall("body"):
                walk(c, b.name)

        walk(root.find("worldbody").find("body"), None)
        meshes = self._load_meshes(mesh_dir, sorted({m for _, m, _ in specs}), cell)
        for body, mesh, rgba in specs:
            V, F = meshes[mesh]
            self.bodies[body].geoms.append(len(self.geoms))
            self.geoms.append(Geom(body, mesh, rgba, V, F))

    def _load_meshes(self, mesh_dir: pathlib.Path, names: Sequence[str], cell: float) -> dict:
        files = [mesh_dir / f"{n}.obj" for n in names]
        stamp = np.array([CACHE_VERSION, cell * 1e6, *[f.stat().st_size for f in files]], np.float64)
        cache = self.dir / "cache.npz"
        if cache.exists():
            try:
                z = np.load(cache)
                if np.array_equal(z["stamp"], stamp):
                    return {n: (z[f"{n}_v"], z[f"{n}_f"]) for n in names}
            except Exception:
                pass
        out = {n: _simplify(*_load_obj(f), cell) for n, f in zip(names, files)}
        try:
            np.savez_compressed(cache, stamp=stamp, **{f"{n}_v": v for n, (v, _) in out.items()},
                                **{f"{n}_f": f for n, (_, f) in out.items()})
        except OSError:
            pass                            # 캐시를 못 써도 그림은 그린다
        return out

    @property
    def n_faces(self) -> int:
        return sum(len(g.faces) for g in self.geoms)

    def fk(self, q: Sequence[float]) -> Dict[str, np.ndarray]:
        q = list(q)
        out: Dict[str, np.ndarray] = {}
        for name in self.order:
            b = self.bodies[name]
            T = (out[b.parent] if b.parent else np.eye(4)) @ b.T
            if b.axis is not None:
                R = np.eye(4)
                R[:3, :3] = Rotation.from_rotvec(b.axis * q[self.joints.index(name)]).as_matrix()
                T = T @ R
            out[name] = T
        return out
