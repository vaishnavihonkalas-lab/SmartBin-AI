import tensorflow as tf
from tensorflow import keras
from dataset import SIZE
def build_model():
    inputs = keras.Input((SIZE,SIZE,3))
    x = keras.layers.RandomFlip('horizontal')(inputs)
    x = keras.layers.RandomRotation(0.05)(x)
    x = keras.layers.RandomZoom(0.1)(x)
    x = keras.layers.Rescaling(1/127.5, offset=-1)(x)
    base = keras.applications.MobileNetV2(input_shape=(SIZE,SIZE,3), include_top=False, weights='imagenet')
    base.trainable = False
    x = base(x, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.2)(x)
    outputs = keras.layers.Dense(4, activation='softmax')(x)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(0.001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model
