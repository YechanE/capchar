"""CapChar 앱 시작점: 설정 읽기 → 장치 프로세스 시작 → GUI.

    python main.py                 # 가짜 장치 (하드웨어 없이 GUI·경로·측정 전체)
    python main.py --hardware      # config.yaml의 UR·RFT로 연결 (아직 실제 장비에서 돌려 보지 않음)

장치(RFT 수신 · 안전 감시 · 실행 스레드 · 로거)는 별도 프로세스에서 돈다 (core/rig_process.py).
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parent


def app_settings(root: pathlib.Path = ROOT, shared=None):
    """이 폴더 전용 설정 (root/settings.ini). 앱 폴더를 복사해도 원본과 설정·저장 폴더를 나눠 쓴다.

    처음 켤 때는 사용자 공통 설정(QSettings "CapChar")을 가져오되, 다른 폴더를 가리키는 로그 저장 위치는 뺀다
    (기본값인 이 폴더의 runs로 저장).
    """
    from PySide6.QtCore import QSettings

    path = root / "settings.ini"
    fresh = not path.exists()
    s = QSettings(str(path), QSettings.IniFormat)
    if fresh:
        shared = shared if shared is not None else QSettings("CapChar", "CapChar")
        for k in shared.allKeys():
            s.setValue(k, shared.value(k))
        log_root = str(s.value("log_root", "") or "")
        if log_root and not pathlib.Path(log_root).resolve().is_relative_to(root.resolve()):
            s.remove("log_root")
        s.sync()
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hardware", action="store_true", help="실제 UR·RFT에 연결")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(pathlib.Path(args.config).read_text(encoding="utf-8"))

    from PySide6.QtWidgets import QApplication, QMessageBox

    from core.experiment import Protocol
    from core.rig_process import RigProxy
    from gui import theme
    from gui.main_window import MainWindow

    app = QApplication(sys.argv)
    theme.apply(app)
    log_root = pathlib.Path((cfg.get("logging") or {}).get("root") or "runs")
    if not log_root.is_absolute():
        log_root = ROOT / log_root
    rig = RigProxy(cfg, hardware=args.hardware, run_root=log_root)
    try:
        rig.start()
    except Exception as e:
        QMessageBox.critical(None, "Could not start devices", f"{type(e).__name__}: {e}")
        rig.close()
        return 1
    p = dict(cfg.get("protocol", {}))
    if not args.hardware:      # 가짜 장치 데모는 짧게
        p.update(force_steps=[0.5, 1.0, 2.0], hold_s=0.6, ramp_Nps=4.0, release_hold_s=0.2)
    p["force_steps"] = tuple(p.get("force_steps", (0.5, 1.0)))
    g = cfg.get("gui", {})
    win = MainWindow(rig, pitch_mm=cfg["sensor"]["pitch_mm"], n=cfg["sensor"]["n"], protocol=Protocol(**p),
                     dry_run_offset=g.get("dry_run_offset", 0.005), jog_speed=g.get("jog_speed", 0.005),
                     draw_spacing_mm=g.get("draw_spacing_mm", 1.0), pad_mm=cfg["sensor"].get("pad_mm"),
                     indenter=cfg.get("indenter"), bounds_mm=cfg["sensor"].get("bounds_mm"),
                     bounds_gap_mm=cfg["sensor"].get("bounds_gap_mm"), fit=cfg.get("fit_path"),
                     settings=app_settings())
    scr = app.primaryScreen().availableGeometry()
    if scr.width() >= 1900 and scr.height() >= 1000:
        win.resize(1900, 980)
        win.show()
    else:                                               # 작은 화면(예: 1920×1080 125 % = 1536×816)은 화면 가득
        win.showMaximized()
    try:
        return app.exec()
    finally:
        rig.close()


if __name__ == "__main__":
    raise SystemExit(main())
