import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prepare import ROOT, CLASSES

SEED=42
SIZE=224

def dataset(df, batch, training=False):
    paths=[str(ROOT/p) for p in df.path]
    labels=df.label.map(CLASSES.index).to_numpy(dtype=np.int32)
    ds=tf.data.Dataset.from_tensor_slices((paths,labels))
    if training:
        ds=ds.shuffle(len(df),seed=SEED,reshuffle_each_iteration=True)
    def decode(path,y):
        image=tf.io.decode_image(tf.io.read_file(path),channels=3,expand_animations=False)
        image.set_shape([None,None,3])
        return tf.image.resize(image,[SIZE,SIZE]),y
    return ds.map(decode,num_parallel_calls=tf.data.AUTOTUNE).batch(batch).prefetch(tf.data.AUTOTUNE)

def model():
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    base=tf.keras.applications.MobileNetV2(input_shape=(SIZE,SIZE,3),include_top=False,weights='imagenet')
    base.trainable=False
    inputs=tf.keras.Input((SIZE,SIZE,3))
    x=tf.keras.Sequential([tf.keras.layers.RandomFlip('horizontal'),tf.keras.layers.RandomRotation(.08),tf.keras.layers.RandomZoom(.1)])(inputs)
    x=tf.keras.layers.Rescaling(1/127.5,offset=-1)(x)
    x=base(x,training=False)
    x=tf.keras.layers.GlobalAveragePooling2D()(x)
    x=tf.keras.layers.Dropout(.25)(x)
    outputs=tf.keras.layers.Dense(len(CLASSES),activation='softmax')(x)
    m=tf.keras.Model(inputs,outputs)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    return m

def fit(m,df,args):
    y=df.label.map(CLASSES.index).to_numpy()
    weights=compute_class_weight('balanced',classes=np.arange(len(CLASSES)),y=y)
    return m.fit(dataset(df,args.batch,True),epochs=args.epochs,class_weight=dict(enumerate(weights)),verbose=2)

def predict(m,df,args):
    return m.predict(dataset(df,args.batch),verbose=0).argmax(axis=1)

def main(args):
    df=pd.read_csv(ROOT/'reports'/'manifest.csv')
    train,test=train_test_split(df,test_size=.2,stratify=df.label,random_state=SEED)
    train=train.reset_index(drop=True)
    assert set(train.sha256).isdisjoint(test.sha256)
    if train.label.value_counts().min()<10:
        raise ValueError('Need at least 10 training images per class.')
    out=ROOT/'reports'; (ROOT/'models').mkdir(exist_ok=True)
    train.to_csv(out/'train_split.csv',index=False)
    test.to_csv(out/'test_split.csv',index=False)
    folds=[]
    for i,(a,b) in enumerate(StratifiedKFold(10,shuffle=True,random_state=SEED).split(train,train.label),1):
        m=model()
        h=fit(m,train.iloc[a],args)
        val=train.iloc[b]
        y=val.label.map(CLASSES.index)
        score=accuracy_score(y,predict(m,val,args))
        folds.append({'fold':i,'accuracy':score,'train_count':len(a),'validation_count':len(b)})
        pd.DataFrame(folds).to_csv(out/'folds.csv',index=False)
        pd.DataFrame(h.history).to_csv(out/f'fold_{i}_history.csv',index=False)
    m=model()
    h=fit(m,train,args)
    pd.DataFrame(h.history).to_csv(out/'final_history.csv',index=False)
    y=test.label.map(CLASSES.index)
    pred=predict(m,test,args)
    cm=confusion_matrix(y,pred,labels=range(4))
    report={'test_accuracy':accuracy_score(y,pred),'test_count':len(test),'cv_mean':float(np.mean([f['accuracy'] for f in folds])),'cv_std':float(np.std([f['accuracy'] for f in folds])),'classification_report':classification_report(y,pred,labels=range(4),target_names=CLASSES,output_dict=True,zero_division=0)}
    (out/'metrics.json').write_text(json.dumps(report,indent=2))
    pd.DataFrame(cm,index=CLASSES,columns=CLASSES).to_csv(out/'confusion_matrix.csv')
    plt.imshow(cm,cmap='Blues');plt.xticks(range(4),CLASSES);plt.yticks(range(4),CLASSES)
    for i in range(4):
        for j in range(4):plt.text(j,i,str(cm[i,j]),ha='center')
    plt.xlabel('Predicted');plt.ylabel('Actual');plt.tight_layout();plt.savefig(out/'confusion_matrix.png');plt.close()
    plt.bar(range(1,11),[f['accuracy'] for f in folds]);plt.ylim(0,1);plt.xlabel('Fold');plt.ylabel('Accuracy');plt.savefig(out/'fold_accuracy.png');plt.close()
    m.save(ROOT/'models'/'smartbin.keras')
    (ROOT/'models'/'labels.json').write_text(json.dumps(CLASSES))
    print(json.dumps(report,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--batch',type=int,default=16)
    main(p.parse_args())
