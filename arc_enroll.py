import os
import cv2
import argparse
import numpy as np
import joblib
from tqdm import tqdm
from ultralytics import YOLO
from arc_utils import ArcFaceONNX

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

    yolo = YOLO(args.yolo_weights); yolo.to("cuda")
    arc = ArcFaceONNX(args.arcface_onnx, providers=["CUDAExecutionProvider","CPUExecutionProvider"])

    # Warm-up
    _ = yolo.predict(source=np.zeros((480,640,3), np.uint8), device=0, verbose=False)
    _ = arc.embed(np.zeros((112,112,3), np.uint8))

    persons = collect_images(args.data_dir)
    if not persons:
        print(f"No person folders found in {args.data_dir}")
        return

    db = {"persons": {}, "protos": {}, "meta": {
        "yolo_weights": args.yolo_weights,
        "arcface_onnx": args.arcface_onnx
    }}

    for name, paths in persons.items():
        embs_all = []
        for path in tqdm(paths, desc=f"Processing {name}"):
            img = cv2.imread(path)
            if img is None:
                continue
            res = yolo.predict(source=img, device=0, verbose=False)[0]

            faces, pts = [], []
            for i, b in enumerate(res.boxes):
                conf = float(b.conf[0].cpu().numpy())
                if conf < args.min_conf:
                    continue
                x1, y1, x2, y2 = map(int, b.xyxy[0].cpu().numpy())
                h, w = img.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                face = img[y1:y2, x1:x2]
                if face.size == 0 or min(face.shape[:2]) < args.min_face:
                    continue
                faces.append(face)
                if getattr(res, "keypoints", None) is not None:
                    pts.append(res.keypoints.xy[i].cpu().numpy().astype(np.float32))
                else:
                    pts.append(None)

            if not faces:
                continue
            if not args.use_all_faces:
                # sadece en büyük yüz
                areas = [f.shape[0] * f.shape[1] for f in faces]
                keep = int(np.argmax(areas))
                faces = [faces[keep]]
                pts = [pts[keep]]

            # batch embed
            E = arc.embed_batch(faces, pts)  # (N,512)
            if E.size:
                embs_all.append(E)

        if embs_all:
            E = np.concatenate(embs_all, axis=0)
            proto = E.mean(axis=0); proto /= (np.linalg.norm(proto) + 1e-8)
            db["persons"][name] = E.astype(np.float32)
            db["protos"][name]  = proto.astype(np.float32)
            print(f"[{name}] {E.shape[0]} embeddings; proto ready.")
        else:
            print(f"[{name}] No valid embeddings.")

    tmp = args.out_db + ".tmp"
    joblib.dump(db, tmp)
    os.replace(tmp, args.out_db)
    print(f"Saved database to {args.out_db}")

if __name__ == "__main__":
    main()
