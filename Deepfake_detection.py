# Import main libraries
import os
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt

# Extra Cloud Storage (comment if not used or put your project id)
# from google.cloud import storage
# storage_client = storage.Client(project='YOUR_PROJECT_ID')

# Clear Cache
from tensorflow.keras import backend as K
K.clear_session()

# Memory Efficiency and Faster Training time
from tensorflow.keras import mixed_precision
policy = mixed_precision.Policy('mixed_float16')
mixed_precision.set_global_policy(policy)

# Set seed for reproducability
seed = 2594
np.random.seed(seed)
tf.random.set_seed(seed)
os.environ['PYTHONHASHSEED'] = str(seed)
print(f"Seed set to: {seed}")

# Load Datasets (modify path as per your folder structure)
train_140k = tf.keras.preprocessing.image_dataset_from_directory(
    './Dataset/Train',  # Change to your relative path
    labels='inferred',
    label_mode='binary',
    image_size=[224, 224],
    interpolation='nearest',
    batch_size=16,
    shuffle=True,
)
print("Training dataset imported")

valid_39k = tf.keras.preprocessing.image_dataset_from_directory(
    './Dataset/Validation',  # Change to your relative path
    labels='inferred',
    label_mode='binary',
    image_size=[224, 224],
    interpolation='nearest',
    batch_size=16,
    shuffle=True,
)
print("Validation dataset imported")

# Take subset initially
train = train_140k.take(40000 // 16)
valid = valid_39k.take(15000 // 16)

print("Train batches:", tf.data.experimental.cardinality(train).numpy())
print("Valid batches:", tf.data.experimental.cardinality(valid).numpy())

# Convert image datatype to float32
def convert_to_float(image, label):
    image = tf.image.convert_image_dtype(image, dtype=tf.float32)
    return image, label

# Caching for better Memory Effeciency
AUTOTUNE = tf.data.experimental.AUTOTUNE
train = train.map(convert_to_float).cache().prefetch(buffer_size=AUTOTUNE)
valid = valid.map(convert_to_float).cache().prefetch(buffer_size=AUTOTUNE)

# Load EfficientNetB0 base model
base_model = tf.keras.applications.EfficientNetB0(
    include_top=False,
    weights='imagenet',
    input_shape=(224, 224, 3),
)
base_model.trainable = False  # Freeze base model

# Build model
from tensorflow.keras import layers
model = keras.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(units=1024, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(units=512, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(units=1, activation='sigmoid'),
])

model.summary()

# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(),
    loss='binary_crossentropy',
    metrics=['binary_accuracy']
)
