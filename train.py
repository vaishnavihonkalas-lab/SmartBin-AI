import argparse
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dataset import load_dataset, CLASSES
from model import build_model
def fit(x,y,epochs,seed):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    model = build_model()
    weights = compute_class_weight('balanced', classes=np.arange(4), y=y)
    model.fit(x,y,epochs=epochs,batch_size=32,class_weight=dict(enumerate(weights)),verbose=2)
    return model
def report(y,p,name):
    result = classification_report(y,p,labels=np.arange(4),target_names=CLASSES,output_dict=True,zero_division=0)
    Path(f'results/{name}.json').write_text(json.dumps(result,indent=2))
    ConfusionMatrixDisplay.from_predictions(y,p,labels=np.arange(4),display_labels=CLASSES,cmap='Blues')
    plt.tight_layout()
    plt.savefig(f'results/{name}.png')
    plt.close()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--epochs',type=int,default=8)
    args=parser.parse_args()
    if args.epochs<1: raise ValueError('Epochs must be positive')
    Path('results').mkdir(exist_ok=True)
    Path('models').mkdir(exist_ok=True)
    x,y=load_dataset()
    x,xt,y,yt=train_test_split(x,y,test_size=0.15,stratify=y,random_state=42)
    cv=StratifiedKFold(10,shuffle=True,random_state=42)
    scores=[]
    oof=np.empty_like(y)
    for fold,(a,b) in enumerate(cv.split(x,y),1):
        m=fit(x[a],y[a],args.epochs,42+fold)
        p=m.predict(x[b],verbose=0).argmax(axis=1)
        oof[b]=p
        scores.append(float(accuracy_score(y[b],p)))
        print('Fold',fold,scores[-1])
    report(y,oof,'cross_validation')
    plt.bar(range(1,11),scores)
    plt.xticks(range(1,11))
    plt.ylim(0,1)
    plt.xlabel('Fold')
    plt.ylabel('Accuracy')
    plt.savefig('results/folds.png')
    plt.close()
    m=fit(x,y,args.epochs,99)
    p=m.predict(xt,verbose=0).argmax(axis=1)
    report(yt,p,'held_out_test')
    summary={'fold_accuracy':scores,'mean_cv_accuracy':float(np.mean(scores)),'std_cv_accuracy':float(np.std(scores)),'test_accuracy':float(accuracy_score(yt,p)),'test_images':len(yt),'epochs':args.epochs}
    Path('results/summary.json').write_text(json.dumps(summary,indent=2))
    m.save('models/waste.keras')
    print(summary)
if __name__=='__main__': main()
