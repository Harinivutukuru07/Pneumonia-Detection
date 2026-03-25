import os
import tensorflow as tf

# Load the trained model
base_path = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_path, "pneumonia_model.h5")
model = tf.keras.models.load_model(model_path)

# Test directory
test_dir = os.path.join(base_path, "test")

datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)

test_generator = datagen.flow_from_directory(
    test_dir,
    target_size=(224,224),
    batch_size=32,
    class_mode='binary',
    shuffle=False
)

loss, accuracy = model.evaluate(test_generator)

print("Test Accuracy:", accuracy)