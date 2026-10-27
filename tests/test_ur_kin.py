"""UR5e 순기구학 · 그림용 역기구학을 실제 장비 값과 비교 (2026-10-26, RTDE와 티치펜던트에서 읽은 값)."""

import math
import unittest

import numpy as np

from core import ur_kin

TCP_115 = [0, 0, 0.115, 0, 0, 0]


class URKinTests(unittest.TestCase):
    def test_fk_matches_real_robot(self):
        q = np.radians([-12.59, -64.29, 137.61, -159.61, -89.68, 91.45])        # RTDE getActualQ
        tcp = ur_kin.joint_points(q, TCP_115)[-1]
        np.testing.assert_allclose(tcp, [-0.4021, -0.0472, -0.0514], atol=1e-3)  # RTDE getActualTCPPose

    def test_ik_finds_the_real_arm_configuration(self):
        q_real = np.radians([-8.45, -78.18, 121.10, -132.17, -89.15, 91.49])     # 티치펜던트 관절 값
        T = ur_kin.frames(q_real)[-1] @ ur_kin.pose_matrix(TCP_115)
        from scipy.spatial.transform import Rotation
        pose = [*T[:3, 3], *Rotation.from_matrix(T[:3, :3]).as_rotvec()]
        q = ur_kin.ik_near(pose, TCP_115)
        self.assertIsNotNone(q)
        np.testing.assert_allclose(np.degrees(q), np.degrees(q_real), atol=0.5)

    def test_ik_unreachable_returns_none(self):
        self.assertIsNone(ur_kin.ik_near([2.0, 0.0, 0.0, math.pi, 0, 0], TCP_115))


class URMeshModelTests(unittest.TestCase):
    """3D 화면용 MJCF 모델 (assets/ur5e): 링크 위치가 실제 장비로 맞춘 DH와 같은 곳에 그려지는지."""

    @classmethod
    def setUpClass(cls):
        from core.ur_mjcf import URModel
        cls.model = URModel()

    def test_links_follow_the_verified_kinematics(self):
        for qd in ([-12.59, -64.29, 137.61, -159.61, -89.68, 91.45], [30, -100, 80, -60, 45, 10]):
            q = np.radians(qd)
            mesh = self.model.fk(q)["wrist_3_link"][:3, 3]
            dh = ur_kin.frames(q)[5][:3, 3]                         # 관절 6 축 원점
            self.assertLess(np.linalg.norm(mesh - dh), 0.002, qd)

    def test_meshes_loaded_and_simplified(self):
        self.assertEqual(self.model.joints, ["shoulder_link", "upper_arm_link", "forearm_link",
                                             "wrist_1_link", "wrist_2_link", "wrist_3_link"])
        self.assertEqual(len(self.model.geoms), 20)
        self.assertTrue(30_000 < self.model.n_faces < 90_000, self.model.n_faces)

    def test_3d_view_off_without_a_real_screen(self):
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication([])
        from gui import robot3d
        if app.platformName() == "offscreen":
            self.assertFalse(robot3d.available())                    # 시험 · 원격 화면에서는 2D만
        self.assertFalse(robot3d.available("UR5"))                   # 메시는 UR5e만
