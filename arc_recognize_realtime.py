import os
import cv2
import time
import argparse
import numpy as np
import joblib
from ultralytics import YOLO
from arc_utils import ArcFaceONNX

# Farklı OpenCV sürümleri için CSRT/KCF erişimi
def make_tracker(kind="csrt"):
    kind = (kind or "csrt").lower()
    # Önce legacy (contrib) API:
    if hasattr(cv2, "legacy"):
        if kind == "kcf" and hasattr(cv2.legacy, "TrackerKCF_create"):
            return cv2.legacy.TrackerKCF_create()
        if hasattr(cv2.legacy, "TrackerCSRT_create"):
            return cv2.legacy.TrackerCSRT_create()
    # Sonra eski non-legacy isimler:
    for name in ( "TrackerKCF_create" if kind=="kcf" else "TrackerCSRT_create",
                  "TrackerKCF_create", "TrackerCSRT_create", "TrackerMOSSE_create"):
        if hasattr(cv2, name):
            return getattr(cv2, name)()
    # Hiçbiri yoksa None (takip devre dışı)
    return None


def open_video_source(src):
    # "0" -> 0, diğer stringler FFMPEG ile denenir
    if src == "0":
        cap = cv2.VideoCapture(0)
        return cap
    # URL/path ise önce FFMPEG ile dene
    cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap = cv2.VideoCapture(src)
    return cap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=str, default="face_db.pkl")
    ap.add_argument("--source", type=str, default="0")
    ap.add_argument("--threshold", type=float, default=0.38)
    ap.add_argument("--yolo_weights", type=str, default="models/yolov8n-face.pt")
    ap.add_argument("--arcface_onnx", type=str, default="models/arcface_r100.onnx")
    ap.add_argument("--min_conf", type=float, default=0.30)
    ap.add_argument("--min_face", type=int, default=40)
    ap.add_argument("--det_every", type=int, default=5)
    ap.add_argument("--tracker", choices=["csrt","kcf","none"], default="csrt")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--enroll_name", type=str, default=None, help="Penceredeyken 'E' ile bu isme örnek ekle")
    args = ap.parse_args()

    # DB
    db = joblib.load(args.db)
    protos = db.get("protos", {})
    if not protos:
        raise RuntimeError("No prototypes in DB. Run arc_enroll.py first.")
    names = sorted(protos.keys())
    P = np.stack([protos[n] for n in names], axis=0)  # (K,512)

    # Modeller
    yolo = YOLO(args.yolo_weights); yolo.to("cuda")
    arc = ArcFaceONNX(args.arcface_onnx, providers=["CUDAExecutionProvider","CPUExecutionProvider"])

    # Warm-up
    _ = yolo.predict(source=np.zeros((480,640,3), np.uint8), device=0, verbose=False)
    _ = arc.embed(np.zeros((112,112,3), np.uint8))

    # Video
    cap = open_video_source(args.source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {args.source}")

    trackers = []               # tracker objeleri listesi
    frame_idx = 0
    last_t = time.time(); fps = 0.0

    best_emb_for_enroll = None  # son kareden en iyi embed

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        H, W = frame.shape[:2]

        recognized = []  # [(x1,y1,x2,y2,name,score)]
        # tracker yoksa ya da 'none' seçiliyse, her karede tespit yap
        do_detect = (args.tracker == "none") or (frame_idx % max(1, args.det_every) == 0) or (len(trackers) == 0)

        if do_detect:
            # --- YOLO tespiti ---
            res = yolo.predict(source=frame, device=0, verbose=False)[0]
            faces, pts, rects = [], [], []
            for i, b in enumerate(res.boxes):
                conf = float(b.conf[0].cpu().numpy())
                if conf < args.min_conf:
                    continue
                x1, y1, x2, y2 = map(int, b.xyxy[0].cpu().numpy())
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(W, x2), min(H, y2)
                roi = frame[y1:y2, x1:x2]
                if roi.size == 0 or min(roi.shape[:2]) < args.min_face:
                    continue
                faces.append(roi); rects.append((x1, y1, x2, y2))
                if getattr(res, "keypoints", None) is not None:
                    pts.append(res.keypoints.xy[i].cpu().numpy().astype(np.float32))
                else:
                    pts.append(None)

            # --- Batch embedding ---
            if faces:
                E = arc.embed_batch(faces, pts)  # (N,512)
                sims = E @ P.T  # (N,K)
                idx = np.argmax(sims, axis=1)
                scr = np.max(sims, axis=1)
                for (x1,y1,x2,y2), j, s in zip(rects, idx, scr):
                    name = names[j] if s >= args.threshold else "Unknown"
                    recognized.append((x1,y1,x2,y2,name,float(s)))

                # En iyi yüzü enroll için sakla
                if len(scr):
                    k_best = int(np.argmax(scr))
                    best_emb_for_enroll = E[k_best].copy()
                else:
                    best_emb_for_enroll = None
            else:
                best_emb_for_enroll = None

            # --- Tracker'ları yenile (tracker aktifse) ---
            trackers = []
            if args.tracker != "none":
                # eğer identity'ler varsa onlardan, yoksa yalın rects'ten kutu başlat
                source_rects = [(x1,y1,x2,y2) for (x1,y1,x2,y2,_,_) in recognized] if recognized else rects
                for (x1,y1,x2,y2) in source_rects:
                    tr = make_tracker(args.tracker)
                    if tr is not None:
                        tr.init(frame, (x1, y1, x2 - x1, y2 - y1))
                        trackers.append(tr)

        else:
            # --- Sadece takip + batch embed ---
            new_trackers = []
            faces, rects = [], []
            for tr in trackers:
                ok, box = tr.update(frame)
                if not ok:
                    continue
                x, y, w, h = box
                x1, y1 = int(max(0, x)), int(max(0, y))
                x2, y2 = int(min(W, x + w)), int(min(H, y + h))
                roi = frame[y1:y2, x1:x2]
                if roi.size == 0 or min(roi.shape[:2]) < args.min_face:
                    continue
                faces.append(roi); rects.append((x1, y1, x2, y2))
                new_trackers.append(tr)
            trackers = new_trackers

            if faces:
                E = arc.embed_batch(faces)  # pts yok; hızlı
                sims = E @ P.T
                idx = np.argmax(sims, axis=1)
                scr = np.max(sims, axis=1)
                for (x1,y1,x2,y2), j, s in zip(rects, idx, scr):
                    name = names[j] if s >= args.threshold else "Unknown"
                    recognized.append((x1,y1,x2,y2,name,float(s)))

                # enroll adayı
                if len(scr):
                    k_best = int(np.argmax(scr))
                    best_emb_for_enroll = E[k_best].copy()
                else:
                    best_emb_for_enroll = None
            else:
                best_emb_for_enroll = None

        # --- Çizimler ---
        for (x1,y1,x2,y2,name,s) in recognized:
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
            label = f"{name} ({s:.2f})"
            cv2.putText(frame, label, (x1, max(20, y1-10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 3)
            cv2.putText(frame, label, (x1, max(20, y1-10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        # FPS (yarı saniyede bir güncelle)
        now = time.time()
        dt = now - last_t
        if dt >= 0.5:
            fps = (2.0 / dt)  # ~yaklaşık (yarım saniyede kaç kare?) -> 1/dt * 0.5 yerine 2/dt
            last_t = now
        cv2.putText(frame, f"FPS~{fps:.1f}  det_every={args.det_every}  trk={args.tracker.upper()}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)
        cv2.putText(frame, f"FPS~{fps:.1f}  det_every={args.det_every}  trk={args.tracker.upper()}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

        # Pencere / Klavye
        if args.show:
            if args.enroll_name:
                cv2.putText(frame, f"[E] add -> {args.enroll_name}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 2)
                cv2.putText(frame, f"[E] add -> {args.enroll_name}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 1)

            cv2.imshow("ArcFace-ONNX + YOLOv8-Face (GPU, fast)", frame)
            k = cv2.waitKey(1) & 0xFF

            # Dinamik ekleme: 'E'
            if k == ord('e') and args.enroll_name and (best_emb_for_enroll is not None):
                db = joblib.load(args.db)
                persons = db.get("persons", {})
                protos  = db.get("protos", {})
                name = args.enroll_name

                if name in persons:
                    Eold = persons[name]
                    E = np.vstack([Eold, best_emb_for_enroll[None, :]])
                else:
                    E = best_emb_for_enroll[None, :]

                proto = E.mean(axis=0); proto /= (np.linalg.norm(proto) + 1e-8)
                persons[name] = E.astype(np.float32); protos[name] = proto.astype(np.float32)

                tmp = args.db + ".tmp"
                joblib.dump({"persons": persons, "protos": protos, "meta": db.get("meta", {})}, tmp)
                os.replace(tmp, args.db)

                if name not in names:
                    names.append(name); P = np.vstack([P, proto[None, :]])
                else:
                    P[names.index(name), :] = proto
                print(f"[E] '{name}' için 1 örnek eklendi. Toplam: {persons[name].shape[0]}")

            if k == 27:  # ESC
                break
        else:
            if cv2.waitKey(1) & 0xFF == 27:
                break

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
