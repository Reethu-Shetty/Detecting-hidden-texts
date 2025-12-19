import os, json
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models, optimizers, callbacks

# ==== paths & hyper-parameters ====
DATA_DIR  = "dataset/aug_symbols"   # augmented dataset
MODEL_DIR = "models"
IMG_SIZE  = (64, 64)
BATCH_SIZE = 32
EPOCHS     = 10   # you can increase later

os.makedirs(MODEL_DIR, exist_ok=True)

# ==== data generators ====
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.15,
)

train_gen = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    shuffle=True,
)

val_gen = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False,
)

num_classes = train_gen.num_classes
print("Classes:", train_gen.class_indices)

# save index → label mapping
idx_to_label = {str(v): k for k, v in train_gen.class_indices.items()}
with open(os.path.join(MODEL_DIR, "symbol_labels.json"), "w", encoding="utf-8") as f:
    json.dump(idx_to_label, f, indent=2)

# ==== CNN model ====
def build_model(input_shape=(64, 64, 1), num_classes=10):
    model = models.Sequential()
    model.add(layers.Conv2D(32, (3,3), activation="relu", input_shape=input_shape))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2,2)))

    model.add(layers.Conv2D(64, (3,3), activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2,2)))

    model.add(layers.Conv2D(128, (3,3), activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.GlobalAveragePooling2D())

    model.add(layers.Dropout(0.4))
    model.add(layers.Dense(128, activation="relu"))
    model.add(layers.Dropout(0.3))
    model.add(layers.Dense(num_classes, activation="softmax"))
    return model

model = build_model(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 1), num_classes=num_classes)
model.compile(
    optimizer=optimizers.Adam(1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# ==== callbacks ====
ckpt = callbacks.ModelCheckpoint(
    os.path.join(MODEL_DIR, "cnn_model.h5"),
    save_best_only=True,
    monitor="val_accuracy",
    mode="max",
)

reduce_lr = callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=1e-6,
)

early = callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
)

# ==== training ====
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    callbacks=[ckpt, reduce_lr, early],
)

model.save(os.path.join(MODEL_DIR, "cnn_model_final.h5"))
print("Training complete. Best model: models/cnn_model.h5")