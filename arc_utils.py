# arc_utils.py (ekler/degisiklikler)

import cv2, numpy as np, onnxruntime as ort

# ArcFace'in referans 5-nokta şablonu (112x112)
ARCREF = np.array([
    [38.2946, 51.6963],  # left eye
    [73.5318, 51.5014],  # right eye
    [56.0252, 71.7366],  # nose
    [41.5493, 92.3655],  # left mouth
    [70.7299, 92.2041],  # right mouth
], dtype=np.float32)

def warp_by_5pts(bgr, pts, out=112):
    # pts: (5,2) in original image (x,y)
    M = cv2.estimateAffinePartial2D(pts.astype(np.float32), ARCREF)[0]
    aligned = cv2.warpAffine(bgr, M, (out, out), flags=cv2.INTER_LINEAR)
    return aligned

class ArcFaceONNX:
    def __init__(self, onnx_path, providers=("CUDAExecutionProvider","CPUExecutionProvider")):
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(onnx_path, sess_options=so, providers=list(providers))
        inp = self.sess.get_inputs()[0]
        self.inp_name = inp.name
        self.out_name = self.sess.get_outputs()[0].name
        shp = [int(s) if isinstance(s, int) else 112 for s in inp.shape]
        self.channel_last = (len(shp)==4 and shp[-1]==3)
        self.size = 112

    def _prep_rgb(self, img_rgb):
        img = img_rgb.astype(np.float32)
        img = (img - 127.5) / 128.0
        if self.channel_last:
            return img[None, ...].astype(np.float32)          # NHWC
        else:
            return np.transpose(img, (2,0,1))[None, ...].astype(np.float32)  # NCHW

    def embed(self, bgr, five_pts=None):
        # five_pts varsa hizala
        if five_pts is not None:
            face = warp_by_5pts(bgr, five_pts, out=self.size)
            rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        else:
            # hizalama yoksa sadece resize + RGB
            rgb = cv2.cvtColor(cv2.resize(bgr, (self.size,self.size)), cv2.COLOR_BGR2RGB)
        x = self._prep_rgb(rgb)
        y = self.sess.run([self.out_name], {self.inp_name: x})[0]  # (1,512)
        # L2 normalize
        n = np.linalg.norm(y, axis=1, keepdims=True) + 1e-8
        return (y / n)[0].astype(np.float32)

    def embed_batch(self, faces_rgb_or_bgr, five_pts_list=None):
        # faces: list of BGR crops; optional list of 5-point landmarks
        arr = []
        for i, bgr in enumerate(faces_rgb_or_bgr):
            pts = None if five_pts_list is None else five_pts_list[i]
            if pts is not None:
                a = warp_by_5pts(bgr, pts, out=self.size)
                rgb = cv2.cvtColor(a, cv2.COLOR_BGR2RGB)
            else:
                rgb = cv2.cvtColor(cv2.resize(bgr, (self.size,self.size)), cv2.COLOR_BGR2RGB)
            arr.append(self._prep_rgb(rgb))
        X = np.concatenate(arr, axis=0)
        Y = self.sess.run([self.out_name], {self.inp_name: X})[0]
        Y = (Y / (np.linalg.norm(Y, axis=1, keepdims=True)+1e-8)).astype(np.float32)
        return Y  # (N,512)