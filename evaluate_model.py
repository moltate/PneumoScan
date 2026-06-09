import tensorflow as tf

img_size = 224
batch_size = 16

# Load test dataset
test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    "dataset/test",
    image_size=(img_size, img_size),
    batch_size=batch_size
)

# Load model
model = tf.keras.models.load_model("models/cnn_model.keras")

# Evaluate
results = model.evaluate(test_ds)

print("\n--- Test Results ---")

# Print all metrics
metrics_dict = dict(zip(model.metrics_names, results))

for name, value in metrics_dict.items():
    print(f"{name}: {value:.4f}")

# ✅ Safely get accuracy (handles naming differences)
accuracy = None
for key in metrics_dict:
    if "accuracy" in key:   # catches 'accuracy' or 'binary_accuracy'
        accuracy = metrics_dict[key]
        break

if accuracy is not None:
    print(f"\nFinal Test Accuracy: {accuracy:.2%}")
else:
    print("\nAccuracy metric not found!")
