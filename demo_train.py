import os

MODELS_DIR = "models"
MODEL = os.path.join(MODELS_DIR, "mobilenet-pis")

BATCH_SIZE = 32
IMAGE_SHAPE = (224, 224)
DATA_DIR = "dataset"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "val")

import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np

# LOAD DATASET FROM DISK.

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    shuffle=True,
    seed=123,
    image_size=IMAGE_SHAPE,
    batch_size=BATCH_SIZE)

validation_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    shuffle=True,
    seed=123,
    image_size=IMAGE_SHAPE,
    batch_size=BATCH_SIZE)

num_classes = len(train_ds.class_names)

print("Classes are:", train_ds.class_names)

# PREPROCESS IMAGES TO CORRECT TYPE AND SIZE.

def preprocess_data(image, label):
    image = tf.cast(image, tf.float32)
    image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
    image = tf.image.resize(image, IMAGE_SHAPE)
    return image, label

train_ds = train_ds.map(preprocess_data)
validation_ds = validation_ds.map(preprocess_data)

# DATA AUGMENTATION - ADD RANDOM CONTRAST, BRIGHTNESS, ZOOM, ROTATION.

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomTranslation(0.1, 0.1),
    tf.keras.layers.RandomContrast(0.1),
    tf.keras.layers.RandomZoom((-0.1, 0.1), (-0.1, 0.1)),
    tf.keras.layers.RandomBrightness((-0.1, 0.2), value_range=(-1.0, 1.0)),
    tf.keras.layers.RandomRotation(0.2),
])

#train_ds = train_ds.map(lambda x, y: (data_augmentation(x), y))
train_ds0 = train_ds.map(lambda x, y: (data_augmentation(x), y))
train_ds1 = train_ds.map(lambda x, y: (data_augmentation(x), y))
train_ds = train_ds.concatenate(train_ds0).concatenate(train_ds1)

train_ds = train_ds.prefetch(tf.data.experimental.AUTOTUNE)
validation_ds = validation_ds.prefetch(tf.data.experimental.AUTOTUNE)

# LOAD MOBILENETV2 BASE MODEL.

from keras.applications import MobileNetV2
from keras.layers import Dense, GlobalAveragePooling2D
from keras.models import Model

base_model =  MobileNetV2(weights='imagenet', include_top=False, input_shape=IMAGE_SHAPE+(3,))

# Add custom classification layers on top
x = base_model.output
x = GlobalAveragePooling2D()(x)
predictions = Dense(num_classes, activation=tf.nn.softmax)(x)

# Create the full model
float_model = Model(inputs=base_model.input, outputs=predictions)

# Freeze layers in the base model
for layer in base_model.layers:
    layer.trainable = True #False

#float_model.summary()

# TRAIN.

EPOCHS = 100 #20

float_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0002),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy']
)

callback = tf.keras.callbacks.EarlyStopping(
    monitor="val_accuracy",
    baseline=0.8,
    min_delta=0.0001, #0.01,
    mode='max',
    patience=10, #5,
    verbose=1,
    restore_best_weights=True,
    start_from_epoch=5,
)

history = float_model.fit(
    train_ds,
    validation_data=validation_ds,
    epochs=EPOCHS,
    callbacks=[callback]
)

float_model.save(MODEL)
