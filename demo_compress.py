import os

MODELS_DIR = "models"
MODEL = os.path.join(MODELS_DIR, "mobilenet-pis")
MODEL_QUANT = os.path.join(MODELS_DIR, "mobilenet-quant-pis")
MODEL_QUANT_KERAS = os.path.join(MODELS_DIR, "mobilenet-quant-pis.keras")

BATCH_SIZE = 32
IMAGE_SHAPE = (224, 224)
DATA_DIR = "dataset"
TRAIN_DIR = os.path.join(DATA_DIR, "train")

import tensorflow as tf

# LOAD THE MODEL BACK.

float_model = tf.keras.models.load_model(MODEL)

# RE-CREATE THE DATASET

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    shuffle=True,
    seed=123,
    image_size=IMAGE_SHAPE,
    batch_size=BATCH_SIZE)

def preprocess_data(image, label):
    image = tf.keras.applications.mobilenet_v2.preprocess_input(tf.cast(image, tf.float32))
    image = tf.image.resize(image, IMAGE_SHAPE)
    return image, label

train_ds = train_ds.map(preprocess_data)

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomContrast(0.1),
    tf.keras.layers.RandomZoom((-0.1, 0.1), (-0.1, 0.1)),
#    tf.keras.layers.RandomBrightness(0.2),
    tf.keras.layers.RandomRotation(0.2),
])

#train_ds = train_ds.map(lambda x, y: (data_augmentation(x), y))

# CREATE REPRESENTATIVE DATASET GENERATOR FOR MCT

from typing import Generator

n_iter = 10

def get_representative_dataset() -> Generator:
    """A function that loads the dataset and returns a representative dataset generator.

    Returns:
        Generator: A generator yielding batches of preprocessed images.
    """
    dataset = train_ds

    def representative_dataset() -> Generator:
        """A generator function that yields batch of preprocessed images.

        Yields:
            A batch of preprocessed images.
        """
        for _ in range(n_iter):
            yield dataset.take(1).get_single_element()[0].numpy()

    return representative_dataset

# Create a representative dataset generator
representative_dataset_gen = get_representative_dataset()

# COMPRESS AND QUANTISE MODEL

import model_compression_toolkit as mct
from model_compression_toolkit.core import QuantizationErrorMethod

# Specify the IMX500-v1 target platform capability (TPC)
tpc = mct.get_target_platform_capabilities("tensorflow", 'imx500', target_platform_version='v1')

# Set the following quantization configurations:
# Choose the desired QuantizationErrorMethod for the quantization parameters search.
# Enable weights bias correction induced by quantization.
# Enable shift negative corrections for improving 'signed' non-linear functions quantization (such as swish, prelu, etc.)
# Set the threshold to filter outliers with z_score of 16.
q_config = mct.core.QuantizationConfig(activation_error_method=QuantizationErrorMethod.MSE,
                                       weights_error_method=QuantizationErrorMethod.MSE,
                                       weights_bias_correction=True,
                                       shift_negative_activation_correction=True,
                                       z_threshold=16)

ptq_config = mct.core.CoreConfig(quantization_config=q_config)

quantized_model, quantization_info = mct.ptq.keras_post_training_quantization(
    in_model=float_model,
    representative_data_gen=representative_dataset_gen,
    core_config=ptq_config,
    target_platform_capabilities=tpc)

# Export the quantized model
mct.exporter.keras_export_model(model=quantized_model, save_model_path=MODEL_QUANT_KERAS)
quantized_model.save(MODEL_QUANT)
