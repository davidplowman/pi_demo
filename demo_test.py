import os

MODELS_DIR = "models"
MODEL = os.path.join(MODELS_DIR, "mobilenet-pis")
MODEL_QUANT = os.path.join(MODELS_DIR, "mobilenet-quant-pis")

BATCH_SIZE = 32
IMAGE_SHAPE = (224, 224)
DATA_DIR = "dataset"
TEST_DIR = os.path.join(DATA_DIR, "test")

import tensorflow as tf
import numpy as np

# LOAD THE MODEL BACK.

quantized_model = tf.keras.models.load_model(MODEL_QUANT)
print("Model loaded")

# RE-CREATE THE DATASET

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    shuffle=True,
    seed=123,
    batch_size=None)

class_names = test_ds.class_names

def preprocess_data_test(image, label):
    image = tf.cast(image, tf.uint8)
    return image, label

test_ds = test_ds.map(preprocess_data_test)

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomTranslation(0.1, 0.1),
    tf.keras.layers.RandomContrast(0.1),
    tf.keras.layers.RandomZoom((-0.1, 0.1), (-0.1, 0.1)),
    tf.keras.layers.RandomBrightness((-0.1, 0.2)),
    tf.keras.layers.RandomRotation(0.2),
])
#test_ds = test_ds.map(lambda x, y: (data_augmentation(x), y))

# VISUALISE RESULTS.

import matplotlib.pyplot as plt

# Preprocess the input image for inference
def preprocess_image_visualization(image):
    image = tf.image.resize(image, (224, 224))
    image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
    return image

# Perform detection on the input image
def detect_objects(model, image):
    image = np.expand_dims(image, axis=0)
    predictions = model.predict(image)
    return predictions

# Get the class label and confidence score of the detected objects
def get_top_prediction(predictions):
    top_idx = np.argsort(predictions)[0][-1]
    top_score = predictions[0][top_idx]
    top_class = class_names[top_idx]
    return top_class, top_score

# Visualize the detections
def visualize_detection(image, cls, score):
    plt.imshow(image)
    plt.text(10, 20, f'{cls}: {score}', color='red')
    plt.axis('off')
    plt.show()

print(class_names)

# Use Ctrl-C to stop displaying the results, and run through the remaining images counting how many are correct.
# Press Ctrl-C again to quit completely.

total = 0
good = {class_name: 0 for class_name in class_names}
show = True
for sample in iter(test_ds): #test_ds.take(4):
    try:
        image = preprocess_image_visualization(sample[0])
        correct = class_names[sample[1].numpy()]
        predictions = detect_objects(quantized_model, image)  # float_model/quantized_model
        cls, score = get_top_prediction(predictions)
        print(f'Class: {cls}, conf: {score} (all scores {predictions}, correct {correct})')
        total += 1
        if correct == cls:
            good[cls] += 1
        if show: # and correct != cls:
            visualize_detection(tf.cast(sample[0], tf.int32), cls, score)
    except KeyboardInterrupt:
        if not show:
            break
        else:
            show = False

print("Total:", total, "of which", sum(good.values()), "were correct", good)
