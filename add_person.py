import os, cv2, time, argparse, joblib, numpy as np
from ultralytics import YOLO
from arc_utils import ArcFaceONNX
from glob import glob

def append_person(db_path, name, new_embs):
    db = joblib.load(db_path)
    persons = db.get("persons", {}); protos = db.get("protos", {})
    E_new = np.stack(new_embs, axis=0)
    if name in persons:
        E = np.vstack([persons[name], E_new])
    else:
        E = E_new
    proto = E.mean(axis=0); proto /= (np.linalg.norm(proto) + 1e-8)
    persons[name] = E.astype(np.float32); protos[name] = proto.astype(np.float32)
    tmp = db_path + ".tmp"; joblib.dump({"persons": persons, "protos": protos, "meta": db.get("meta", {})}, tmp)
    os.replace(tmp, db_path)
    print(f"[OK] '{name}' eklendi. Toplam örnek: {E.shape[0]}  -> {db_path}")

def collect_from_folder(yolo, arc, folder, min_conf=0.3, min_face=40, use_all=False):
    paths = sorted([p for ext in ("*.jpg","*.jpeg","*.png","*.bmp","*.webp")
                    for p in glob(os.path.join(folder, ext))])
    embs = []
    for p in paths:
        img = cv2.imread(p); 
        if img is None: continue
        res = yolo.predict(source=img, device=0, verbose=False)[0]
        faces, pts = [], []
        for i, b in enumerate(res.boxes):
            conf=float(b.conf[0].cpu().numpy())
            if conf<min_conf: continue
            x1,y1,x2,y2 = map(int, b.xyxy[0].cpu().numpy())
            h,w=img.shape[:2]
            x1,y1=max(0,x1),max(0,y1); x2,y2=min(w,x2),min(h,y2)
            face=img[y1:y2, x1:x2]
            if face.size==0 or min(face.shape[:2])<min_face: continue
            faces.append(face)
            kp = res.keypoints.xy[i].cpu().numpy().astype(np.float32) if getattr(res,"keypoints",None) is not None else None
            pts.append(kp)
        if not faces: continue
        # en büyük yüz istiyorsan:
        if not use_all:
            areas = [f.shape[0]*f.shape[1] for f in faces]
            k = int(np.argmax(areas))
            faces, pts = [faces[k]], [pts[k]]
        E = arc.embed_batch(faces, pts)
        if E.size: embs.extend(list(E))
    return embs

def collect_from_camera(yolo, arc, wanted=50, min_conf=0.3, min_face=40):
    cap=cv2.VideoCapture(0)
    if not cap.isOpened(): raise RuntimeError("Kamera açılamadı")
    embs=[]
    print("[INFO] Kameradan topluyoruz. 'q' = çıkış.")
    while len(embs)<wanted:
        ret, frame = cap.read()
        if not ret: break
        res = yolo.predict(source=frame, device=0, verbose=False)[0]
        faces, pts = [], []
        for i, b in enumerate(res.boxes):
            conf=float(b.conf[0].cpu().numpy())
            if conf<min_conf: continue
            x1,y1,x2,y2 = map(int, b.xyxy[0].cpu().numpy())
            h,w=frame.shape[:2]
            x1,y1=max(0,x1),max(0,y1); x2,y2=min(w,x2),min(h,y2)
            face=frame[y1:y2, x1:x2]
            if face.size==0 or min(face.shape[:2])<min_face: continue
            faces.append(face)
            kp = res.keypoints.xy[i].cpu().numpy().astype(np.float32) if getattr(res,"keypoints",None) is not None else None
            pts.append(kp)
        if faces:
            E = arc.embed_batch(faces, pts)
            if E.size:
                embs.extend(list(E))
                cv2.putText(frame, f"samples: {len(embs)}/{wanted}", (10,30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0),2)
        cv2.imshow("enroll", frame)
        k=cv2.waitKey(1)&0xFF
        if k==ord('q'): break
    cap.release(); cv2.destroyAllWindows()
    return embs

def main():
    ap=argparse.ArgumentParser("Dinamik kişi ekleme")
    ap.add_argument("--db", type=str, default="face_db.pkl")
    ap.add_argument("--name", type=str, required=True)
    ap.add_argument("--mode", choices=["folder","camera"], default="folder")
    ap.add_argument("--folder", type=str)
    ap.add_argument("--wanted", type=int, default=50)
    ap.add_argument("--yolo_weights", type=str, default="models/yolov8n-face.pt")
    ap.add_argument("--arcface_onnx", type=str, default="models/arcface_r100.onnx")
    ap.add_argument("--min_conf", type=float, default=0.30)
    ap.add_argument("--min_face", type=int, default=40)
    ap.add_argument("--use_all_faces", action="store_true")
    args=ap.parse_args()

    if not os.path.exists(args.db):
        raise FileNotFoundError(f"DB yok: {args.db}")

    yolo = YOLO(args.yolo_weights); yolo.to('cuda')
    arc  = ArcFaceONNX(args.arcface_onnx, providers=["CUDAExecutionProvider","CPUExecutionProvider"])

    if args.mode=="folder":
        if not args.folder: raise ValueError("--folder gerekli")
        embs = collect_from_folder(yolo, arc, args.folder, args.min_conf, args.min_face, args.use_all_faces)
    else:
        embs = collect_from_camera(yolo, arc, args.wanted, args.min_conf, args.min_face)

    if not embs:
        print("[WARN] Geçerli yüz/embedding toplanamadı.")
        return
    append_person(args.db, args.name, embs)

if __name__=="__main__":
    main()
