from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import cv2
import os

app = Flask(__name__)

IMG_SIZE = 224

if not os.path.exists("static"):
    os.makedirs("static")

# Load model
model = tf.keras.models.load_model("models/best_phase2.keras")


# ---------------- SYMPTOM ----------------
def symptom_analysis(symptoms):
    score = 0
    if symptoms["fever"]: score += 2
    if symptoms["cough"]: score += 2
    if symptoms["breathlessness"]: score += 3
    if symptoms["chest_pain"]: score += 3
    if symptoms["fatigue"]: score += 1

    if score >= 7:
        return "HIGH RISK"
    elif score >= 4:
        return "MEDIUM RISK"
    else:
        return "LOW RISK"


# ---------------- PREPROCESS ----------------
def preprocess_xray(image_path):
    img = cv2.imread(image_path)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        img = img[y:y+h, x:x+w]

    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

    img_array = np.expand_dims(img_rgb, axis=0).astype(np.float32)

    return img_resized, img_array


# ---------------- PREDICT ----------------
def predict_image(img_array):
    prediction = model.predict(img_array)[0][0]

    if prediction > 0.5:
        return "PNEUMONIA", float(prediction)
    else:
        return "NORMAL", float(1 - prediction)


# ---------------- ROUTES ----------------
@app.route("/", methods=["GET", "POST"])
def home():

    if request.method == "POST":

        if "image" not in request.files:
            return render_template("index.html")

        file = request.files["image"]

        if file.filename == "":
            return render_template("index.html")

        temp_path = os.path.join("static", "temp_upload.jpg")
        file.save(temp_path)

        # Prediction pipeline
        img_visual, img_tensor = preprocess_xray(temp_path)
        prediction, confidence = predict_image(img_tensor)

        # Symptoms
        symptoms = {
            "fever": "fever" in request.form,
            "cough": "cough" in request.form,
            "breathlessness": "breathlessness" in request.form,
            "chest_pain": "chest_pain" in request.form,
            "fatigue": "fatigue" in request.form
        }

        symptom_result = symptom_analysis(symptoms)

        # Final Decision
        if prediction == "PNEUMONIA":
            final = "HIGH CHANCE OF PNEUMONIA"
        elif symptom_result == "HIGH RISK":
            final = "POSSIBLE PNEUMONIA"
        else:
            final = "LOW RISK"

        return render_template(
            "index.html",
            prediction=prediction,
            confidence=round(confidence, 3),
            symptom_result=symptom_result,
            final=final,
            image=temp_path
        )

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)
