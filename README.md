# ArcFace (ONNX) + YOLOv8-Face — Yüz Tanıma (InsightFace GEREKMEZ)

Bu sürüm **InsightFace paketi olmadan** çalışır. Yalnızca **ONNXRuntime** ile ArcFace ONNX modeli kullanır.
Böylece `numpy 2.x` ile de sorunsuz kurulum yapılır ve `inference` gibi paketlerle çakışma engellenir.

## 1) Kurulum
```bash
python -m venv venv
# Windows: venv\Scripts\activate
# Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
```

## 2) Modeller
- `models/yolov8n-face.pt` — YOLOv8-Face ağırlığı (yüz tespiti)
- `models/arcface_r100.onnx` — 112x112 ArcFace ONNX (ör. glint360k/r100 veya benzeri)
  - Girdi: NCHW (1,3,112,112), RGB, normalize: `(img - 127.5)/128.0`
  - Çıktı: (1,512) embedding

> Bu iki dosyayı kendiniz indirip `models/` klasörüne koyun.

## 3) Veri
```
dataset/
  Ahmet/
    001.jpg ...
  Mehmet/
    001.jpg ...
```

## 4) Kayıt (Embedding DB)
```bash
python arc_enroll.py --data_dir dataset --out_db face_db.pkl

```

## 5) Tanıma
### Kamera
```bash
python arc_recognize_realtime.py --db face_db.pkl --source 0 --show
python arc_recognize_realtime.py --db face_db.pkl --source http://192.168.1.23:4747/video  --show
python arc_recognize_realtime.py --db face_db.pkl --source "http://192.168.1.23:4747/video" --show --det_every 6 --tracker csrt --threshold 0.40

```
### Tek görsel
```bash
python arc_recognize_image.py --db face_db.pkl --image path/to/img.jpg --out out.jpg
```

## 6) Eşik
`--threshold` varsayılan 0.38 (0.35–0.45 aralığını deneyin).

## 7) Notlar
- Bu sürüm **InsightFace bağımlılığı yok**. Sadece ONNXRuntime + YOLOv8-Face.
- Ön işleme: RGB, 112x112, `(x - 127.5)/128.0`, ardından L2 normalize embedding.


8-) kişi ekleme:
python add_person.py --db face_db.pkl --name "Mehmet" --mode folder --folder "D:\foto\Mehmet"