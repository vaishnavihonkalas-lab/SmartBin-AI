from pathlib import Path
import argparse, shutil, hashlib
import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parent
CLASSES = ['glass', 'metal', 'paper', 'plastic']

def prepare(source):
    rows, seen = [], {}
    for p in sorted(Path(source).rglob('*')):
        if not p.is_file() or p.suffix.lower() not in {'.jpg','.jpeg','.png','.webp'}:
            continue
        label = p.parent.name.lower()
        if label not in CLASSES:
            continue
        image = cv2.imread(str(p))
        if image is None:
            print('Unreadable:', p)
            continue
        digest = hashlib.sha256(image.tobytes()+str(image.shape).encode()).hexdigest()
        if digest in seen:
            if seen[digest] != label:
                raise ValueError(f'Conflicting duplicate label: {p}')
            continue
        seen[digest] = label
        target = ROOT/'dataset'/label/(digest+p.suffix.lower())
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p,target) if p.resolve()!=target.resolve() else None
        rows.append(dict(path=str(target.relative_to(ROOT)),label=label,sha256=digest,width=image.shape[1],height=image.shape[0]))
    df = pd.DataFrame(rows)
    if df.empty or set(df.label)!=set(CLASSES):
        raise ValueError('All four class folders must contain readable images.')
    (ROOT/'reports').mkdir(exist_ok=True)
    df.to_csv(ROOT/'reports'/'manifest.csv',index=False)
    print(df.label.value_counts())
    return df

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',help='Manually extracted Kaggle directory')
    prepare(parser.parse_args().source)
