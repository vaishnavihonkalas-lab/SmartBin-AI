import cv2
from PIL import Image
import numpy as np
from dataset import SIZE
def capture(predictor):
    cap=cv2.VideoCapture(0)
    try:
        if not cap.isOpened(): raise RuntimeError('Cannot open webcam')
        result=None
        while True:
            ok,frame=cap.read()
            if not ok: raise RuntimeError('Cannot read webcam')
            cv2.imshow('SPACE: classify, Q: quit',frame)
            key=cv2.waitKey(1)&255
            if key==ord('q'): return None
            if key==32:
                rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                result=predictor.predict(np.asarray(Image.fromarray(rgb).resize((SIZE,SIZE))))
                return result
    finally:
        cap.release()
        cv2.destroyAllWindows()
