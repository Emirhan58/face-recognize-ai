import os
import cv2
import time
import argparse
import numpy as np
import joblib
from ultralytics import YOLO
from arc_utils import ArcFaceONNX

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=str, default="face_db.pkl")
    ap.add_argument("--source", type=str, default="0")
    ap.add_argument("--threshold", type=float, default=0.38)
    ap.add_argument("--yolo_weights", type=str, default="models/yolov8n-face.pt")
    ap.add_argument("--arcface_onnx", type=str, default="models/arcface_r100.onnx")
    ap.add_argument("--min_conf", type=float, default=0.3)
    ap.add_argument("--min_face", type=int, default=40)
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    db = joblib.load(args.db)
    protos = db.get("protos", {})
    if not protos:
        raise RuntimeError("No prototypes in DB. Run arc_enroll.py first.")
    names = sorted(protos.keys())
    P = np.stack([protos[n] for n in names], axis=0)

    yolo = YOLO(args.yolo_weights)
    yolo.to("cuda")
    arc = ArcFaceONNX(args.arcface_onnx)

    source = 0 if args.source == "0" else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")

    last_t = time.time(); fps = 0.0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        res = yolo.predict(source=frame, device=0, verbose=False)[0]
        boxes = []
        for b in res.boxes:
            conf = float(b.conf[0].cpu().numpy())
            if conf < args.min_conf:
                continue
            x1,y1,x2,y2 = map(int, b.xyxy[0].cpu().numpy())
            boxes.append((x1,y1,x2,y2,conf))

        for (x1,y1,x2,y2,conf) in boxes:
            h,w = frame.shape[:2]
            x1,y1 = max(0,x1), max(0,y1)
            x2,y2 = min(w,x2), min(h,y2)
            face = frame[y1:y2, x1:x2]
            if face.size == 0: 
                continue
            if min(face.shape[:2]) < args.min_face:
                continue
            emb = arc.embed(face)
            sims = np.dot(P, emb)  # P ve emb L2-norm'lu: dot=cosine
            idx = int(np.argmax(sims))
            best = float(sims[idx])
            name = names[idx] if best >= args.threshold else "Unknown"

            cv2.rectangle(frame, (x1,y1),(x2,y2),(0,255,0),2)
            label = f"{name} ({best:.2f})"
            cv2.putText(frame, label, (x1, max(20, y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 3)
            cv2.putText(frame, label, (x1, max(20, y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        now = time.time(); dt = now - last_t
        if dt >= 0.5:
            fps = 1.0 / max(dt, 1e-6)
            last_t = now
        cv2.putText(frame, f"FPS~{fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 3)
        cv2.putText(frame, f"FPS~{fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

        if args.show:
            cv2.imshow("ArcFace-ONNX + YOLOv8-Face", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
