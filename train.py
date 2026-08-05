# train.py
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'   # quiet CPU warnings (optional)

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

IMG_SIZE = (224, 224)      # image size the model expects
BATCH_SIZE = 32
EPOCHS = 2               
NUM_CLASSES = 5            # Mild, Moderate, No_DR, Proliferate_DR, Severe

TRAIN_DIR = "dataset/train"
VAL_DIR   = "dataset/val"


train_datagen = ImageDataGenerator(
    rescale=1./255,               # normalize pixels to [0,1]
    rotation_range=10,            # light augmentation
    width_shift_range=0.05,
    height_shift_range=0.05,
    zoom_range=0.05,
    horizontal_flip=True
)
val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'      # 5 classes → one-hot labels
)

val_gen = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)


model = models.Sequential([
    layers.Input(shape=(*IMG_SIZE, 3)),
    layers.Conv2D(32, 3, activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(64, 3, activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(128, 3, activation='relu'),
    layers.MaxPooling2D(),

    layers.Flatten(),
    layers.Dropout(0.5),
    layers.Dense(128, activation='relu'),
    layers.Dense(NUM_CLASSES, activation='softmax')   # 5-class output
])


model.compile(
    optimizer=Adam(learning_rate=1e-3),   # safe default, no weight_decay
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

callbacks = [
    EarlyStopping(patience=3, restore_best_weights=True, monitor='val_accuracy'),
    ModelCheckpoint("model_2_retrained.h5", monitor='val_accuracy', save_best_only=True)
]


history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    callbacks=callbacks
)

model.save("model_2_final.h5")
print("Training complete. Best model saved as model_2_retrained.h5")

