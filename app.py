from flask import Flask, render_template, request

import numpy as np

from tensorflow.keras.utils import load_img, img_to_array

from tensorflow.keras.models import load_model

import mlflow

import os

 

app = Flask(__name__)

 

model = load_model("digit_model.keras")

 

# MLflow setup

mlflow.set_tracking_uri("sqlite:///mlflow.db ")

mlflow.set_experiment("Digit Recognition")

 

 

@app.route("/", methods=["GET", "POST"])

def home():

    prediction = None

 

    if request.method == "POST":

        file = request.files["image"]

 

        if file and file.filename:

            file_path = "test.png"

            file.save(file_path)

 

            # Load image

            img = load_img(

                file_path,

                target_size=(28, 28),

                color_mode="grayscale"

            )

 

            img = img_to_array(img)

            img = np.expand_dims(img, axis=0)

            img = img / 255.0

 

            # Invert dark digits on white backgrounds

            if img.mean() > 0.5:

                img = 1.0 - img

 

            # Predict digit

            result = model.predict(img, verbose=0)

            prediction = int(np.argmax(result))

            confidence = float(np.max(result))

 

            # Log prediction to MLflow

            with mlflow.start_run():

                mlflow.log_param("predicted_digit", prediction)

                mlflow.log_metric("confidence", confidence)

 

            os.remove(file_path)

 

    return render_template(

        "index.html",

        prediction=prediction

    )

 

 

if __name__ == "__main__":


    app.run(debug=True)