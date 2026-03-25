import os
import sys
import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt

# Load trained model
base_path = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_path, "pneumonia_model.h5")
model = tf.keras.models.load_model(model_path)

# Get image path from terminal input
if len(sys.argv) < 2:
    print("Usage: python gradcam.py <image_path>")
    print("\nAvailable images:")
    for category in ["Normal", "Pneumonia"]:
        cat_path = os.path.join(base_path, "test", category)
        if os.path.exists(cat_path):
            files = os.listdir(cat_path)
            print(f"\n{category}:")
            for f in sorted(files)[:3]:
                print(f"  - test\\{category}\\{f}")
            print(f"  ... and {len(files) - 3} more")
    sys.exit()

img_path = sys.argv[1]

# Check if file exists, provide helpful error if not
if not os.path.exists(img_path):
    print(f"ERROR: File not found: {img_path}")
    print("\nAvailable images in test/Pneumonia/:")
    pneumonia_dir = os.path.join(base_path, "test", "Pneumonia")
    if os.path.exists(pneumonia_dir):
        files = sorted(os.listdir(pneumonia_dir))
        for f in files[:5]:
            print(f"  - test\\Pneumonia\\{f}")
        print(f"  ... and {len(files) - 5} more")
    print("\nAvailable images in test/Normal/:")
    normal_dir = os.path.join(base_path, "test", "Normal")
    if os.path.exists(normal_dir):
        files = sorted(os.listdir(normal_dir))
        for f in files[:5]:
            print(f"  - test\\Normal\\{f}")
        print(f"  ... and {len(files) - 5} more")
    sys.exit(1)

# Load and preprocess image
img = tf.keras.utils.load_img(img_path, target_size=(224,224))
img_array = tf.keras.utils.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Get last convolution layer from MobileNetV2
last_conv_layer = model.get_layer("Conv_1")

# Create gradient model
grad_model = tf.keras.models.Model(
    [model.inputs],
    [last_conv_layer.output, model.output]
)

# Compute gradients
with tf.GradientTape() as tape:
    conv_outputs, predictions = grad_model(img_array)
    loss = predictions[:,0]

# Print prediction
prob = predictions[0][0].numpy()
print(f"Pneumonia probability: {prob:.4f}")
if prob > 0.5:
    print("Prediction: Pneumonia")
else:
    print("Prediction: Normal")

grads = tape.gradient(loss, conv_outputs)

# Global average pooling of gradients
pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))
conv_outputs = conv_outputs[0]

# Generate heatmap
heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
heatmap = tf.squeeze(heatmap)

heatmap = np.maximum(heatmap,0)
heatmap /= np.max(heatmap)

# Load original image
img_original = cv2.imread(img_path)

# Resize heatmap to image size
heatmap = cv2.resize(np.array(heatmap), (img_original.shape[1], img_original.shape[0]))
heatmap = np.uint8(255 * heatmap)

# Apply heatmap color
heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

# Overlay heatmap on original image
superimposed = cv2.addWeighted(img_original,0.6,heatmap,0.4,0)

# Show result
plt.imshow(cv2.cvtColor(superimposed, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.title("Grad-CAM Pneumonia Detection")
plt.show()