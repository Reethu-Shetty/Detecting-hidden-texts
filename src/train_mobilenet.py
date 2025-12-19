# src/train_mobilenet.py
import os, json
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator

DATA_DIR = "../dataset/aug_symbols"
MODEL_DIR = "../models"
IMG_SIZE = (96,96)
BATCH_SIZE = 24
EPOCHS = 25

train_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.15,
                                   rotation_range=12, width_shift_range=0.08,
                                   height_shift_range=0.08, zoom_range=0.12)
train_gen = train_datagen.flow_from_directory(DATA_DIR, target_size=IMG_SIZE,
                                              color_mode="rgb", batch_size=BATCH_SIZE,
                                              class_mode="categorical", subset="training")
val_gen = train_datagen.flow_from_directory(DATA_DIR, target_size=IMG_SIZE,
                                            color_mode="rgb", batch_size=BATCH_SIZE,
                                            class_mode="categorical", subset="validation")
num_classes = train_gen.num_classes
mapping = {str(v): k for k, v in train_gen.class_indices.items()}
os.makedirs(MODEL_DIR, exist_ok=True)
with open(os.path.join(MODEL_DIR, "symbol_labels.json"), "w") as f:
    json.dump(mapping, f, indent=2)

base = MobileNetV2(weights="imagenet", include_top=False, input_shape=(IMG_SIZE[0],IMG_SIZE[1],3))
x = base.output
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.4)(x)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dropout(0.3)(x)
preds = layers.Dense(num_classes, activation="softmax")(x)

model = models.Model(inputs=base.input, outputs=preds)
for layer in base.layers:
    layer.trainable = False  # freeze base

model.compile(optimizer=optimizers.Adam(learning_rate=1e-3),
              loss="categorical_crossentropy", metrics=["accuracy"])

ckpt = callbacks.ModelCheckpoint(os.path.join(MODEL_DIR, "cnn_model.h5"), save_best_only=True, monitor="val_accuracy")
reduce_lr = callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)

model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS, callbacks=[ckpt, reduce_lr])

# Unfreeze some top layers if you want to fine-tune further