import cv2
import numpy as np
import onnxruntime as ort

class ArcFaceONNX:
    def __init__(self, onnx_path: str, providers=None):
        if providers is None:
            providers = ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(
            onnx_path,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        inp = self.sess.get_inputs()[0]
        self.inp_name = inp.name
        self.out_name = self.sess.get_outputs()[0].name

        # Girdi şeklini oku (dinamik olabilir)
        # Örn: [1, 3, 112, 112]  -> NCHW
        #      [1, 112, 112, 3]  -> NHWC
        shape = inp.shape
        # int değilse (None, 'batch', 'dim') 112 kabul et
        shape = [int(s) if isinstance(s, int) else 112 for s in shape]
        self.input_shape = shape
        # Kanal sonda mı?
        self.channel_last = (len(shape) == 4 and shape[-1] == 3)
        # Hedef boyut
        self.size = 112 if 112 in shape else 112  # çoğu model 112x112

    @staticmethod
    def _normalize_rgb(img_rgb):
        img = img_rgb.astype(np.float32)
        # ArcFace standardı
        img = (img - 127.5) / 128.0
        return img

    def preprocess_bgr(self, bgr):
        # BGR -> RGB, resize
        img_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img_rgb = cv2.resize(img_rgb, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        img = self._normalize_rgb(img_rgb)

        if self.channel_last:
            # NHWC -> (1,112,112,3)
            x = img[None, ...]
        else:
            # NCHW -> (1,3,112,112)
            x = np.transpose(img, (2, 0, 1))[None, ...]
        return x.astype(np.float32)

    @staticmethod
    def l2_normalize(x, eps=1e-8):
        n = np.linalg.norm(x, axis=1, keepdims=True) + eps
        return x / n

    def embed(self, bgr):
        x = self.preprocess_bgr(bgr)
        y = self.sess.run([self.out_name], {self.inp_name: x})[0]  # (1,512)
        y = self.l2_normalize(y).astype(np.float32)
        return y[0]

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = a / (np.linalg.norm(a) + 1e-8)
    b = b / (np.linalg.norm(b) + 1e-8)
    return float(np.dot(a, b))
