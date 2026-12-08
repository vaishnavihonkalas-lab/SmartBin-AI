from pathlib import Path
import hashlib
import kagglehub
from PIL import Image, ImageOps
import numpy as np
CLASSES = ['glass','metal','paper','plastic']
SIZE = 160
def load_image(path):
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert('RGB').resize((SIZE,SIZE)), dtype=np.uint8)
def load_dataset():
    root = Path(kagglehub.dataset_download('asdasdasasdas/garbage-classification'))
    images, labels, seen = [], [], {}
    for p in sorted(root.rglob('*')):
        if p.suffix.lower() not in ('.jpg','.jpeg','.png'): continue
        label = p.parent.name.lower()
        if label not in CLASSES: continue
        try:
            x = load_image(p)
        except (OSError, ValueError) as e:
            print('Skipped unreadable:', p, e)
            continue
        key = hashlib.sha256(x.tobytes()).hexdigest()
        if key in seen:
            if seen[key] != label: raise ValueError('Conflicting duplicate labels')
            continue
        seen[key] = label
        images.append(x)
        labels.append(CLASSES.index(label))
    y = np.array(labels)
    counts = np.bincount(y.astype(int), minlength=4)
    print(dict(zip(CLASSES, counts.tolist())))
    if min(counts)<10: raise ValueError('Not enough images in each class')
    return np.stack(images), y
if __name__ == '__main__':
    load_dataset()
