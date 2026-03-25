# predict.py
import os
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# build paths relative to this script, not the current working directory
base_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_dir, "..", "pneumonia_model.h5")
model = tf.keras.models.load_model(model_path)

# allow the user to specify an image path on the command line
import sys

if len(sys.argv) >= 2:
    sample_path = sys.argv[1]
else:
    sample_path = os.path.join(base_dir, "sample_xray.jpg")
    if not os.path.exists(sample_path):
        print("Usage: python predict.py <image_path>")
        print("no default sample_xray.jpg found in xray/", sample_path)
        sys.exit(1)

img = image.load_img(sample_path, target_size=(224,224))
img_array = image.img_to_array(img)
img_array = img_array/255.0
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)

if prediction[0][0] > 0.5:
    print("PNEUMONIA DETECTED")
else:
    print("NORMAL")

