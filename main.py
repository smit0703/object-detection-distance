"""
Object Detection & Distance Estimation
YOLOv8 + Monocular Camera Focal Length Method
B.E. Project | Computer Engineering | MBIT, CVM University

Run: python main.py            (webcam)
     python main.py --source video.mp4
"""

import cv2
import argparse
import numpy as np
from ultralytics import YOLO

# ── Known object widths in cm (for distance estimation) ──────────────
KNOWN_WIDTHS = {
    "person":     45,
    "car":       180,
    "bottle":      7,
    "cell phone":  7,
    "book":       21,
    "cup":         8,
    "chair":      50,
    "laptop":     35,
}

# ── Camera focal length (calibrate with calibrate.py first) ──────────
FOCAL_LENGTH = 615.0   # pixels — update after calibration


def estimate_distance(known_width_cm: float, perceived_width_px: float) -> float:
    """Estimate distance using focal length formula."""
    if perceived_width_px <= 0:
        return -1.0
    return (known_width_cm * FOCAL_LENGTH) / perceived_width_px


def run(source=0, model_path="yolov8n.pt", conf=0.45):
    model = YOLO(model_path)
    cap   = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"❌ Cannot open source: {source}")
        return

    print("✅ Running — Press Q to quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, conf=conf, verbose=False)

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                label   = model.names[int(box.cls[0])]
                conf_sc = float(box.conf[0])

                width_px = x2 - x1
                distance = -1.0

                if label in KNOWN_WIDTHS:
                    distance = estimate_distance(KNOWN_WIDTHS[label], width_px)

                # Color by distance
                if distance < 0:
                    color = (200, 200, 200)
                elif distance < 80:
                    color = (0, 0, 255)     # Red — close
                elif distance < 200:
                    color = (0, 165, 255)   # Orange — medium
                else:
                    color = (0, 255, 0)     # Green — far

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                dist_text = f"{distance:.0f} cm" if distance > 0 else "?"
                label_str = f"{label} | {conf_sc:.2f} | {dist_text}"

                cv2.rectangle(frame, (x1, y1-22), (x1 + len(label_str)*9, y1), color, -1)
                cv2.putText(frame, label_str, (x1+2, y1-6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        # FPS display
        cv2.imshow("Object Detection & Distance Estimation", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=0,           help="0=webcam or video path")
    parser.add_argument("--model",  default="yolov8n.pt", help="YOLOv8 model path")
    parser.add_argument("--conf",   type=float, default=0.45)
    args = parser.parse_args()
    run(args.source, args.model, args.conf)
