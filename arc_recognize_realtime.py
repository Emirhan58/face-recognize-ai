import os
import cv2
import time
import argparse
import numpy as np
import joblib
from ultralytics import YOLO
from arc_utils import ArcFaceONNX

# ArcFace 5-nokta referansı (112x112)
ARCREF = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)

def warp_by_5pts(bgr, pts, out=112):
    try:
        M, _ = cv2.estimateAffinePartial2D(pts.astype(np.float32), ARCREF)
        if M is None: return None
        return cv2.warpAffine(bgr, M, (out, out), flags=cv2.INTER_LINEAR)
    except Exception:
        return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=str, default="face_db.pkl")
    ap.add_argument("--source", type=str, default="0")
    ap.add_argument("--threshold", type=float, default=0.38)
    ap.add_argument("--yolo_weights", type=str, default="models/yolov8n-face.pt")
    ap.add_argument("--arcface_onnx", type=str, default="models/arcface_r100.onnx")
    ap.add_argument("--min_conf", type=float, default=0.30)
    ap.add_argument("--min_face", type=int, default=40)
    ap.add_argument("--show", action="store_true")
    # Dinamik ekleme
    ap.add_argument("--enroll_name", type=str, default=None, help="Penceredeyken 'E' ile bu isme örnek ekle")
    args = ap.parse_args()

    # DB yükle
    db = joblib.load(args.db)
    protos = db.get("protos", {})
    if not protos:
        raise RuntimeError("No prototypes in DB. Run arc_enroll.py first.")
    names = sorted(protos.keys())
    P = np.stack([protos[n] for n in names], axis=0)  # (K,512)

    # Modeller
    yolo = YOLO(args.yolo_weights)
    yolo.to("cuda")
    arc = ArcFaceONNX(args.arcface_onnx, providers=["CUDAExecutionProvider","CPUExecutionProvider"])

    # Video kaynağı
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
            x1, y1, x2, y2 = map(int, b.xyxy[0].cpu().numpy())
            boxes.append((x1, y1, x2, y2, conf))

        # En iyi yüzün embedding'ini sakla (E tuşu için)
        best_emb_for_enroll = None
        best_rect_for_draw = None
        best_score_for_enroll = -1.0
        best_name_for_draw = "Unknown"

        for i, (x1, y1, x2, y2, conf) in enumerate(boxes):
            h, w = frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            face = frame[y1:y2, x1:x2]
            if face.size == 0: 
                continue
            if min(face.shape[:2]) < args.min_face:
                continue

            # 5-nokta hizalama
            aligned = None
            if getattr(res, "keypoints", None) is not None:
                try:
                    kp = res.keypoints.xy[i].cpu().numpy().astype(np.float32)  # (5,2)
                    aligned = warp_by_5pts(frame, kp, out=112)
                except Exception:
                    aligned = None
            crop = aligned if aligned is not None else face

            emb = arc.embed(crop)
            sims = np.dot(P, emb)  # (K,)
            idx = int(np.argmax(sims))
            best = float(sims[idx])
            name = names[idx] if best >= args.threshold else "Unknown"

            # çizim
            cv2.rectangle(frame, (x1,y1),(x2,y2),(0,255,0),2)
            label = f"{name} ({best:.2f})"
            cv2.putText(frame, label, (x1, max(20, y1-10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 3)
            cv2.putText(frame, label, (x1, max(20, y1-10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            # enroll için en büyük kutuyu/puanı seç
            area = (x2-x1)*(y2-y1)
            score = best + 1e-4*area
            if score > best_score_for_enroll:
                best_score_for_enroll = score
                best_emb_for_enroll = emb
                best_rect_for_draw = (x1,y1,x2,y2)
                best_name_for_draw = name

        # FPS
        now = time.time(); dt = now - last_t
        if dt >= 0.5:
            fps = 1.0 / max(dt, 1e-6)
            last_t = now
        cv2.putText(frame, f"FPS~{fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 3)
        cv2.putText(frame, f"FPS~{fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

        # Pencerede göster
        if args.show:
            if args.enroll_name:
                cv2.putText(frame, f"[E] add -> {args.enroll_name}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 3)
                cv2.putText(frame, f"[E] add -> {args.enroll_name}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

            cv2.imshow("ArcFace-ONNX + YOLOv8-Face (GPU, aligned)", frame)
            k = cv2.waitKey(1) & 0xFF

            # Dinamik ekleme: 'E'
            if k == ord('e') and args.enroll_name and best_emb_for_enroll is not None:
                # DB'yi oku, kişiye ekle, proto'yu güncelle
                db = joblib.load(args.db)
                persons = db.get("persons", {})
                protos  = db.get("protos", {})
                name = args.enroll_name

                if name in persons:
                    E = persons[name]
                    E = np.vstack([E, best_emb_for_enroll[None, :]])
                else:
                    E = best_emb_for_enroll[None, :]

                proto = E.mean(axis=0)
                proto = proto / (np.linalg.norm(proto) + 1e-8)

                persons[name] = E.astype(np.float32)
                protos[name]  = proto.astype(np.float32)

                # güvenli yaz
                db["persons"] = persons
                db["protos"]  = protos
                tmp = args.db + ".tmp"
                joblib.dump(db, tmp)
                os.replace(tmp, args.db)

                # RAM'deki matrisleri de güncelle ki anında etkisi olsun
                if name not in names:
                    names.append(name)
                    P = np.vstack([P, proto[None, :]])
                else:
                    # var olan satırı güncelle
                    j = names.index(name)
                    P[j, :] = proto

                print(f"[E] '{name}' için 1 örnek eklendi. Toplam: {persons[name].shape[0]}")

            if k == 27:  # ESC
                break

        else:
            # show yoksa sadece ESC benzeri interrupt için küçük bekleme
            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
