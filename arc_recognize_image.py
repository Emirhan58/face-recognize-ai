import os
import cv2
import argparse
import numpy as np
import joblib
from ultralytics import YOLO
from arc_utils import ArcFaceONNX

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=str, default="face_db.pkl")
    ap.add_argument("--image", type=str, required=True)
    ap.add_argument("--out", type=str, default="out.jpg")
    ap.add_argument("--threshold", type=float, default=0.38)
    ap.add_argument("--yolo_weights", type=str, default="models/yolov8n-face.pt")
    ap.add_argument("--arcface_onnx", type=str, default="models/arcface_r100.onnx")
    ap.add_argument("--min_conf", type=float, default=0.30)
    ap.add_argument("--min_face", type=int, default=40)
    args = ap.parse_args()

    db = joblib.load(args.db)
    protos = db.get("protos", {})
    if not protos:
        raise RuntimeError("No prototypes in DB. Run arc_enroll.py first.")
    names = sorted(protos.keys())
    P = np.stack([protos[n] for n in names], axis=0)  # (K,512)

    yolo = YOLO(args.yolo_weights); yolo.to("cuda")
    arc = ArcFaceONNX(args.arcface_onnx, providers=["CUDAExecutionProvider","CPUExecutionProvider"])

    img = cv2.imread(args.image)
    if img is None:
        raise RuntimeError(f"Cannot read image: {args.image}")

    res = yolo.predict(source=img, device=0, verbose=False)[0]
    faces, pts, rects = [], [], []
    for i, b in enumerate(res.boxes):
        conf = float(b.conf[0].cpu().numpy())
        if conf < args.min_conf:
            continue
        x1,y1,x2,y2 = map(int, b.xyxy[0].cpu().numpy())
        h,w = img.shape[:2]
        x1,y1 = max(0,x1), max(0,y1)
        x2,y2 = min(w,x2), min(h,y2)
        face = img[y1:y2, x1:x2]
        if face.size == 0 or min(face.shape[:2]) < args.min_face:
            continue
        faces.append(face); rects.append((x1,y1,x2,y2))
        if getattr(res, "keypoints", None) is not None:
            pts.append(res.keypoints.xy[i].cpu().numpy().astype(np.float32))
        else:
            pts.append(None)

    if faces:
        E = arc.embed_batch(faces, pts)  # (N,512)
        sims = E @ P.T  # (N,K)
        best_idx = np.argmax(sims, axis=1)
        best_sc  = np.max(sims, axis=1)
        for (x1,y1,x2,y2), j, s in zip(rects, best_idx, best_sc):
            name = names[j] if s >= args.threshold else "Unknown"
            cv2.rectangle(img, (x1,y1),(x2,y2), (0,255,0), 2)
            label = f"{name} ({s:.2f})"
            cv2.putText(img, label, (x1, max(20, y1-10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 3)
            cv2.putText(img, label, (x1, max(20, y1-10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    cv2.imwrite(args.out, img)
    print(f"Saved annotated image to {args.out}")

if __name__ == "__main__":
    main()
