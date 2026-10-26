#!/usr/bin/env python3
"""Record one session to the 76-column CSV the loader expects.

Three streams are merged on the sensor clock:
  serial    4 resistance channels + 3-axis accelerometer + 3-axis orientation
  camera    21 MediaPipe hand landmarks in 3D
  keyboard  the letter key held down, which is the gesture label

Column layout (76), header row required:
  0        timestamp (s from start)
  1-4      ch0..ch3                  (the model reads ch0, ch1)
  5-7      acc_x, acc_y, acc_z
  8-10     ori_x, ori_y, ori_z
  11       label                      0 = rest; a=10 ... z=35
  12       timestamp2 (repeated, kept for format compatibility)
  13-75    0_x, 0_y, 0_z ... 20_x, 20_y, 20_z

Run headless by default; --gui adds a live plot window (needs PyQt6 and
pyqtgraph). For a rest-only calibration recording press nothing, or pass
--no-keyboard so every row is labelled 0.
"""
import argparse, csv, sys, time, pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import config as cfg

HEADER = (["timestamp"] + [f"ch{i}" for i in range(4)]
          + ["acc_x", "acc_y", "acc_z", "ori_x", "ori_y", "ori_z", "label",
             "timestamp2"]
          + [f"{i}_{ax}" for i in range(21) for ax in ("x", "y", "z")])

LABEL_OF_KEY = {chr(ord("a") + i): 10 + i for i in range(26)}


class Landmarks:
    """MediaPipe hand landmarker over one camera."""
    def __init__(self, model_path, camera_index):
        import cv2, mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        self.cv2, self.mp = cv2, mp
        self.cap = cv2.VideoCapture(camera_index)
        if not self.cap.isOpened():
            raise RuntimeError(f"camera {camera_index} did not open")
        self.detector = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                num_hands=1))
        self.last = [0.0] * 63

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            return self.last
        rgb = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)
        res = self.detector.detect(
            self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        if res.hand_landmarks:
            self.last = [v for lm in res.hand_landmarks[0]
                         for v in (lm.x, lm.y, lm.z)]
        return self.last

    def close(self):
        self.cap.release()


class Keys:
    """Whichever letter key is held down, as a label code."""
    def __init__(self):
        import keyboard
        self.keyboard = keyboard

    def read(self):
        for key, code in LABEL_OF_KEY.items():
            if self.keyboard.is_pressed(key):
                return code
        return 0


class Recorder:
    """Opens the three streams and yields one CSV row per serial sample."""

    def __init__(self, out, use_camera=True, use_keyboard=True):
        import serial
        if not cfg.SERIAL_PORT or not cfg.SERIAL_BAUD:
            raise SystemExit("set SERIAL_PORT and SERIAL_BAUD in config.py")
        self.port = serial.Serial(cfg.SERIAL_PORT, cfg.SERIAL_BAUD, timeout=1)
        self.hands = Landmarks(cfg.HAND_LANDMARKER, cfg.CAMERA_INDEX) if use_camera else None
        self.keys = Keys() if use_keyboard else None
        self.path = pathlib.Path(out)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(self.path, "w", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(HEADER)
        self.start = time.time()
        self.rows = 0

    def step(self):
        raw = self.port.readline().decode("utf-8", "ignore").strip().split(",")
        if len(raw) < 10:
            return None
        try:
            values = [float(x) for x in raw[:10]]
        except ValueError:
            return None
        t = time.time() - self.start
        label = 0 if self.keys is None else self.keys.read()
        lm = [0.0] * 63 if self.hands is None else self.hands.read()
        row = [t] + values + [label, t] + lm
        self.writer.writerow(row)
        self.rows += 1
        return row

    def close(self):
        self.file.close()
        self.port.close()
        if self.hands:
            self.hands.close()
        print(f"\nwrote {self.rows} rows to {self.path}")


def run_headless(rec, seconds):
    """Record without a window, printing progress."""
    print(f"recording {seconds:.0f}s -> {rec.path}   (ctrl-c to stop early)")
    try:
        while time.time() - rec.start < seconds:
            row = rec.step()
            if row and rec.rows % 200 == 0:
                print(f"  {row[0]:6.1f}s  {rec.rows} rows", end="\r", flush=True)
    except KeyboardInterrupt:
        print("\nstopped")
    rec.close()


def run_gui(rec, seconds):
    """Same recorder, with a live plot of the four channels."""
    import pyqtgraph as pg
    from PyQt6 import QtWidgets, QtCore

    app = QtWidgets.QApplication(sys.argv)
    win = pg.GraphicsLayoutWidget(title=f"recording -> {rec.path.name}")
    win.resize(900, 520)
    plot = win.addPlot(row=0, col=0, title="resistance channels")
    plot.addLegend(); plot.showGrid(x=True, y=True)
    curves = [plot.plot(pen=pg.intColor(i, 4), name=f"ch{i}") for i in range(4)]
    status = win.addLabel("", row=1, col=0)
    buf = [[] for _ in range(4)]
    keep = 600
    label_name = dict(zip(cfg.LABEL_CODES, cfg.LABEL_NAMES))

    def tick():
        for _ in range(16):
            row = rec.step()
            if row is None:
                continue
            for i in range(4):
                buf[i].append(row[1 + i])
                if len(buf[i]) > keep:
                    buf[i].pop(0)
        for i in range(4):
            curves[i].setData(buf[i])
        elapsed = time.time() - rec.start
        label = label_name.get(int(row[11]), "rest") if row else "-"
        status.setText(f"{elapsed:5.1f}s / {seconds:.0f}s   rows {rec.rows}   label {label}")
        if elapsed >= seconds:
            timer.stop(); rec.close(); app.quit()

    timer = QtCore.QTimer(); timer.timeout.connect(tick); timer.start(16)
    win.show()
    app.exec()
    if not rec.file.closed:
        rec.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="CSV to write")
    ap.add_argument("--seconds", type=float, default=90.0)
    ap.add_argument("--gui", action="store_true", help="live plot window")
    ap.add_argument("--no-camera", action="store_true",
                    help="write zeros for the landmarks (sensor-only capture)")
    ap.add_argument("--no-keyboard", action="store_true",
                    help="label every row 0; use this for a calibration recording")
    a = ap.parse_args()
    rec = Recorder(a.out, use_camera=not a.no_camera,
                   use_keyboard=not a.no_keyboard)
    (run_gui if a.gui else run_headless)(rec, a.seconds)


if __name__ == "__main__":
    main()
