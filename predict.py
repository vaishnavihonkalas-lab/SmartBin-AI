from pathlib import Path
import numpy as np
import tensorflow as tf
from dataset import CLASSES, load_image
SUGGESTIONS={'glass':'Recycle glass where accepted; handle broken glass safely.','metal':'Clean and recycle accepted metal items.','paper':'Keep recyclable paper clean and dry.','plastic':'Check local recycling rules for this plastic.'}
class Predictor:
    def __init__(self):
        path=Path('models/waste.keras')
        if not path.exists(): raise FileNotFoundError('Run python train.py first.')
        self.model=tf.keras.models.load_model(path,compile=False)
    def predict(self,rgb):
        p=self.model.predict(np.expand_dims(rgb,0),verbose=0)[0]
        label=CLASSES[int(np.argmax(p))]
        score=float(np.max(p))
        suggestion=SUGGESTIONS[label] if score>=0.65 else 'Low confidence: verify manually or capture another image.'
        return f'{label.title()} | {score:.1%}\n{suggestion}'
    def file(self,path):
        return self.predict(load_image(path))
