import os
import cv2
import argparse
import numpy as np
import joblib
from tqdm import tqdm
from ultralytics import YOLO
from arc_utils import ArcFaceONNX

# ---- ArcFace 112x112 referans 5-nokta şablonu (RGB) ----
ARCREF = np.array([
    [38.2946, 51.6963],   # left eye
    [73.5318, 51.5014],   # right eye
    [56.0252, 71.7366],   # nose
    [41.5493, 92.3655],   # left mouth
    [70.7299, 92.2041],   # right mouth
], dtype=np.float32)

def warp_by_5pts(bgr, pts, out=112):
    """pts: (5,2) float32, (x,y) in image coords"""
    try:
        M, _ = cv2.estimateAffinePartial2D(pts.astype(np.float32), ARCREF)
        if M is None:
            return None
        aligned = cv2.warpAffine(bgr, M, (out, out), flags=cv2.INTER_LINEAR)
        return aligned
    except Exception:
        return None

def collect_images(data_dir):
    persons = {}
    for name in sorted(os.listdir(data_dir)):
        pdir = os.path.join(data_dir, name)
        if not os.path.isdir(pdir):
            continue
        imgs = [os.path.join(pdir, f) for f in os.listdir(pdir)
                if f.lower().endswith((".jpg",".jpeg",".png",".bmp",".webp"))]
        if imgs:
            persons[name] = sorted(imgs)
    return persons

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="dataset")
    ap.add_argument("--out_db", type=str, default="face_db.pkl")
    ap.add_argument("--yolo_weights", type=str, default="models/yolov8n-face.pt")
    ap.add_argument("--arcface_onnx", type=str, default="models/arcface_r100.onnx")
    ap.add_argument("--min_conf", type=float, default=0.30)
    ap.add_argument("--min_face", type=int, default=40)
    ap.add_argument("--use_all_faces", action="store_true")
    args = ap.parse_args()

    yolo = YOLO(args.yolo_weights)
    yolo.to("cuda")  # GPU
    arc = ArcFaceONNX(args.arcface_onnx, providers=["CUDAExecutionProvider","CPUExecutionProvider"])

    persons = collect_images(args.data_dir)
    if not persons:
        print(f"No person folders found in {args.data_dir}")
        return

    db = {"persons": {}, "protos": {}, "meta": {
        "yolo_weights": args.yolo_weights,
        "arcface_onnx": args.arcface_onnx
    }}

    for name, paths in persons.items():
        embs = []
        for path in tqdm(paths, desc=f"Processing {name}"):
            img = cv2.imread(path)
            if img is None:
                continue

            # YOLO tahmini (GPU)
            res = yolo.predict(source=img, device=0, verbose=False)[0]

            boxes = []
            for b in res.boxes:
                conf = float(b.conf[0].cpu().numpy())
                if conf < args.min_conf:
                    continue
                x1, y1, x2, y2 = map(int, b.xyxy[0].cpu().numpy())
                boxes.append((x1, y1, x2, y2, conf))
            if not boxes:
                continue

            if not args.use_all_faces:
                boxes.sort(key=lambda bb: (bb[2]-bb[0])*(bb[3]-bb[1]), reverse=True)
                boxes = [boxes[0]]

            for i, (x1, y1, x2, y2, _) in enumerate(boxes):
                h, w = img.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                face = img[y1:y2, x1:x2]
                if face.size == 0:
                    continue
                if min(face.shape[:2]) < args.min_face:
                    continue

                # 5-nokta varsa hizala
                aligned = None
                if getattr(res, "keypoints", None) is not None:
                    try:
                        kp = res.keypoints.xy[i].cpu().numpy().astype(np.float32)  # (5,2) abs coords
                        aligned = warp_by_5pts(img, kp, out=112)
                    except Exception:
                        aligned = None

                crop = aligned if aligned is not None else face
                emb = arc.embed(crop)  # (512,)
                embs.append(emb)

        if embs:
            E = np.stack(embs, axis=0)
            proto = E.mean(axis=0)
            proto = proto / (np.linalg.norm(proto) + 1e-8)
            db["persons"][name] = E.astype(np.float32)
            db["protos"][name] = proto.astype(np.float32)
            print(f"[{name}] {len(E)} embeddings; proto ready.")
        else:
            print(f"[{name}] No valid embeddings.")

    # güvenli kaydet
    tmp = args.out_db + ".tmp"
    joblib.dump(db, tmp)
    os.replace(tmp, args.out_db)
    print(f"Saved database to {args.out_db}")

if __name__ == "__main__":
    main()