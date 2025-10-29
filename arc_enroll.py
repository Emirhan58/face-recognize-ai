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
    ap.add_argument("--min_conf", type=float, default=0.3)
    ap.add_argument("--min_face", type=int, default=40)
    ap.add_argument("--use_all_faces", action="store_true")
    args = ap.parse_args()

    yolo = YOLO(args.yolo_weights)
    yolo.to("cuda")
    arc = ArcFaceONNX(args.arcface_onnx)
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
            res = yolo.predict(source=img, device=0, verbose=False)[0]
            boxes = []
            for b in res.boxes:
                conf = float(b.conf[0].cpu().numpy())
                if conf < args.min_conf:
                    continue
                x1,y1,x2,y2 = map(int, b.xyxy[0].cpu().numpy())
                boxes.append((x1,y1,x2,y2,conf))
            if not boxes:
                continue
            if not args.use_all_faces:
                boxes.sort(key=lambda bb: (bb[2]-bb[0])*(bb[3]-bb[1]), reverse=True)
                boxes = [boxes[0]]
            for (x1,y1,x2,y2,_) in boxes:
                h,w = img.shape[:2]
                x1,y1 = max(0,x1), max(0,y1)
                x2,y2 = min(w,x2), min(h,y2)
                face = img[y1:y2, x1:x2]
                if face.size == 0: 
                    continue
                fh, fw = face.shape[:2]
                if min(fh, fw) < args.min_face:
                    continue
                emb = arc.embed(face)  # (512,)
                embs.append(emb)

        if embs:
            E = np.stack(embs, axis=0)
            proto = E.mean(axis=0)
            proto = proto / (np.linalg.norm(proto)+1e-8)
            db["persons"][name] = E
            db["protos"][name] = proto
            print(f"[{name}] {len(E)} embeddings; proto ready.")
        else:
            print(f"[{name}] No valid embeddings.")

    joblib.dump(db, args.out_db)
    print(f"Saved database to {args.out_db}")

if __name__ == "__main__":
    main()
