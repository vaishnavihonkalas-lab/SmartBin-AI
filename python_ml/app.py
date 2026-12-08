import hashlib, json, sqlite3
from pathlib import Path
import cv2
import numpy as np
import streamlit as st
import tensorflow as tf

ROOT=Path(__file__).resolve().parent
ADVICE={'glass':'Handle carefully. Wrap broken glass securely and follow local collection rules.','metal':'Empty and separate accepted metal items for recycling.','paper':'Keep clean and dry paper separate for recycling.','plastic':'Empty and clean accepted plastic containers for dry waste collection.'}
st.set_page_config(page_title='Smart Bin AI',page_icon='♻️')
st.title('♻️ Smart Bin AI')
st.caption('Identify waste, dispose responsibly, earn green points.')
@st.cache_resource
def load():
    return tf.keras.models.load_model(ROOT/'models'/'smartbin.keras'),json.loads((ROOT/'models'/'labels.json').read_text())
def database():
    db=sqlite3.connect(ROOT/'rewards.db')
    db.execute('CREATE TABLE IF NOT EXISTS rewards (digest TEXT PRIMARY KEY, label TEXT, points INTEGER)')
    return db
with database() as db:
    points=db.execute('SELECT COALESCE(SUM(points),0) FROM rewards').fetchone()[0]
st.metric('Green points',points)
if not (ROOT/'models'/'smartbin.keras').exists():
    st.warning('Train the model first using train.py.')
    st.stop()
m,labels=load()
mode=st.radio('Image source',['Upload','Camera'])
file=st.file_uploader('Waste photo',type=['jpg','jpeg','png']) if mode=='Upload' else st.camera_input('Capture waste')
if file:
    raw=file.getvalue()
    image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    if image is None:
        st.error('Unreadable image');st.stop()
    rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    st.image(rgb,channels='RGB')
    x=cv2.resize(rgb,(224,224)).astype(np.float32)
    probs=m.predict(x[None],verbose=0)[0]
    label=labels[int(np.argmax(probs))]
    confidence=float(max(probs))
    st.bar_chart(dict(zip(labels,map(float,probs))))
    if confidence<.70:
        message='I am uncertain. Check the material manually.'
        st.warning(message)
    else:
        message=f'This appears to be {label}. '+ADVICE[label]
        st.success(f'{label.title()} — {confidence:.1%}')
        st.info(message)
        if st.button('Confirm responsible disposal (+10 points)'):
            digest=hashlib.sha256(rgb.tobytes()+str(rgb.shape).encode()).hexdigest()
            with database() as db:
                cursor=db.execute('INSERT OR IGNORE INTO rewards VALUES (?,?,?)',(digest,label,10))
                if cursor.rowcount:st.success('10 points awarded.')
                else:st.info('Already rewarded for this image.')
            st.rerun()
    if st.button('Speak advice'):
        try:
            import pyttsx3
            engine=pyttsx3.init()
            engine.say(message)
            engine.runAndWait()
        except Exception as exc:
            st.warning(f'Local speech unavailable: {exc}')
st.caption('Four-class model only; confidence is not proof of correctness. Points are self-reported. Voice plays on the computer running Streamlit.')
