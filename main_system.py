import tensorflow as tf
import numpy as np
import cv2

IMG_SIZE = 224

model = tf.keras.models.load_model("models/cnn_model.keras")


def symptom_analysis(symptoms):
    score = 0

    if symptoms["fever"]:
        score += 2
    if symptoms["cough"]:
        score += 2
    if symptoms["breathlessness"]:
        score += 3
    if symptoms["chest_pain"]:
        score += 3
    if symptoms["fatigue"]:
        score += 1

    if score >= 7:
        return "HIGH RISK"
    elif score >= 4:
        return "MEDIUM RISK"
    else:
        return "LOW RISK"


def get_input(question):
    ans = input(question + " (yes/no): ").strip().lower()
    return ans == "yes"


def predict_image(image_path):
    img = tf.keras.preprocessing.image.load_img(
        image_path, target_size=(IMG_SIZE, IMG_SIZE)
    )
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]

    if prediction > 0.5:
        return "PNEUMONIA", float(prediction)
    else:
        return "NORMAL", float(1 - prediction)


def generate_gradcam(model, image_path, IMG_SIZE):

    img = tf.keras.preprocessing.image.load_img(
        image_path, target_size=(IMG_SIZE, IMG_SIZE)
    )
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)

    base_model = model.layers[2]

    last_conv_layer = None
    for layer in reversed(base_model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv_layer = layer.name
            break

    print("Using last conv layer:", last_conv_layer)

    conv_model = tf.keras.models.Model(
        inputs=base_model.input,
        outputs=base_model.get_layer(last_conv_layer).output
    )

    classifier_input = tf.keras.Input(shape=base_model.output.shape[1:])
    x = classifier_input

    for layer in model.layers[3:]:
        x = layer(x)

    classifier_model = tf.keras.models.Model(classifier_input, x)

    with tf.GradientTape() as tape:
        conv_outputs = conv_model(img_array)
        tape.watch(conv_outputs)

        predictions = classifier_model(conv_outputs)
        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # ✅ FIXED INDENTATION + IMPROVEMENT
    heatmap = np.maximum(heatmap, 0)
    heatmap[heatmap < 0.5] = 0

    if np.max(heatmap) != 0:
        heatmap /= np.max(heatmap)

    heatmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
    heatmap = np.uint8(255 * heatmap)

    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    original = cv2.imread(image_path)
    original = cv2.resize(original, (IMG_SIZE, IMG_SIZE))

    superimposed = cv2.addWeighted(original, 0.7, heatmap, 0.3, 0)

    cv2.imwrite("gradcam_result.jpg", superimposed)

    print("GradCAM saved as gradcam_result.jpg")


if __name__ == "__main__":

    print("\n--- SYMPTOM CHECK ---")

    symptoms = {
        "fever": get_input("Do you have fever?"),
        "cough": get_input("Do you have cough?"),
        "breathlessness": get_input("Do you have breathlessness?"),
        "chest_pain": get_input("Do you have chest pain?"),
        "fatigue": get_input("Do you feel fatigue?")
    }

    symptom_result = symptom_analysis(symptoms)

    print("\nSymptom Risk:", symptom_result)

    print("\n--- IMAGE CHECK ---")
    image_path = input("Enter image path: ")

    prediction, confidence = predict_image(image_path)

    print("Model Prediction:", prediction)
    print("Confidence:", confidence)

    generate_gradcam(model, image_path, IMG_SIZE)

    print("\n--- FINAL RESULT ---")

    # ✅ IMPROVED DECISION LOGIC
    if prediction == "PNEUMONIA":
        print("FINAL: HIGH CHANCE OF PNEUMONIA")
    elif prediction == "NORMAL" and symptom_result == "HIGH RISK":
        print("FINAL: POSSIBLE PNEUMONIA (Symptoms high, model normal)")
    else:
        print("FINAL: LOW RISK")
