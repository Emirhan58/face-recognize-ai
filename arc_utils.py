import cv2, numpy as np, onnxruntime as ort

# ArcFace 112x112 referans 5-nokta
ARCREF = np.array([
    [38.2946, 51.6963],  # left eye
    [73.5318, 51.5014],  # right eye
    [56.0252, 71.7366],  # nose
    [41.5493, 92.3655],  # left mouth
    [70.7299, 92.2041],  # right mouth
], dtype=np.float32)

def warp_by_5pts(bgr, pts, out=112):
    M, _ = cv2.estimateAffinePartial2D(pts.astype(np.float32), ARCREF)
    if M is None:
        return None
    return cv2.warpAffine(bgr, M, (out, out), flags=cv2.INTER_LINEAR)

class ArcFaceONNX:
    def __init__(self, onnx_path, providers=("CUDAExecutionProvider","CPUExecutionProvider")):
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = 2
        self.sess = ort.InferenceSession(onnx_path, sess_options=so, providers=list(providers))
        inp = self.sess.get_inputs()[0]
        self.inp_name = inp.name
        self.out_name = self.sess.get_outputs()[0].name
        shp = [int(s) if isinstance(s, int) else 112 for s in inp.shape]
        self.channel_last = (len(shp) == 4 and shp[-1] == 3)
        self.size = 112

    def _prep_rgb(self, img_rgb):
        img = img_rgb.astype(np.float32)
        img = (img - 127.5) / 128.0
        if self.channel_last:  # NHWC
            return img[None, ...].astype(np.float32)
        return np.transpose(img, (2, 0, 1))[None, ...].astype(np.float32)  # NCHW

    def _prep_face(self, bgr, five_pts=None):
        if five_pts is not None:
            aligned = warp_by_5pts(bgr, five_pts, out=self.size)
            if aligned is not None:
                bgr = aligned
        bgr = cv2.resize(bgr, (self.size, self.size))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return self._prep_rgb(rgb)

    def embed(self, bgr, five_pts=None):
        x = self._prep_face(bgr, five_pts)
        y = self.sess.run([self.out_name], {self.inp_name: x})[0]  # (1,512)
        y = y / (np.linalg.norm(y, axis=1, keepdims=True) + 1e-8)
        return y[0].astype(np.float32)

    def embed_batch(self, faces_bgr, five_pts_list=None):
        arr = []
        for i, bgr in enumerate(faces_bgr):
            pts = None if five_pts_list is None else five_pts_list[i]
            arr.append(self._prep_face(bgr, pts))
        X = np.concatenate(arr, axis=0) if arr else np.empty((0, 3, self.size, self.size), np.float32)
        if X.shape[0] == 0:
            return np.empty((0, 512), np.float32)
        Y = self.sess.run([self.out_name], {self.inp_name: X})[0]
        Y = Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-8)
        return Y.astype(np.float32)  # (N,512)
