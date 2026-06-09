import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

img_size = 224
batch_size = 16

test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    "dataset/test",
    image_size=(img_size, img_size),
    batch_size=batch_size,
    shuffle=False # Crucial for matching labels
)

model = tf.keras.models.load_model("models/cnn_model.keras")

# Get Predictions
print("Evaluating...")
predictions = model.predict(test_ds)
# Convert probabilities (0.0 to 1.0) to class IDs (0 or 1)
predicted_classes = (predictions > 0.5).astype("int32").flatten()

# Get True Labels
true_classes = np.concatenate([y for x, y in test_ds], axis=0)

print("\nConfusion Matrix:")
print(confusion_matrix(true_classes, predicted_classes))

print("\nClassification Report:")
print(classification_report(true_classes, predicted_classes, target_names=test_ds.class_names))

loss, accuracy = model.evaluate(test_ds)
print(f"\nFinal Test Accuracy: {accuracy:.2%}")
