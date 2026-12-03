import tensorflow as tf

import numpy as np

import matplotlib.pyplot as plt

 

# ==========================================================

# 1. LOAD A PRE-TRAINED CNN MODEL

# ==========================================================

 

# MobileNetV2 is a CNN model already trained on ImageNet

model = tf.keras.applications.MobileNetV2(

    weights="imagenet"

)

 

 

# ==========================================================

# 2. LOAD IMAGE

# ==========================================================

 

# Load the image

# Change "cat.jpg" to your image file name

image = tf.keras.utils.load_img(

    "cat.jpg",

    target_size=(224, 224)

)

 

# Convert image into numerical array

image = tf.keras.utils.img_to_array(image)

 

# Add batch dimension

# Shape changes from:

# (224, 224, 3)

# to:

# (1, 224, 224, 3)

image = np.expand_dims(image, axis=0)

 

# Prepare the image for MobileNetV2

image = tf.keras.applications.mobilenet_v2.preprocess_input(image)

 

 

# ==========================================================

# 3. GET THE LAST CNN LAYER

# ==========================================================

 

# This layer contains the important image features

last_layer = model.get_layer("Conv_1")

 

 

# ==========================================================

# 4. CREATE A MODEL FOR EXPLAINABILITY

# ==========================================================

 

# This model gives us:

# 1. CNN feature maps

# 2. Final prediction

explain_model = tf.keras.models.Model(

    model.input,

    [last_layer.output, model.output]

)

 

 

# ==========================================================

# 5. FIND IMPORTANT PARTS OF THE IMAGE

# ==========================================================

 

# GradientTape is used to find

# which image features are important for the prediction

with tf.GradientTape() as tape:

 

    # Get CNN features and prediction

    features, prediction = explain_model(image)

 

    # Find the class predicted by the model

    class_id = tf.argmax(prediction[0])

 

    # Get the prediction score of that class

    score = prediction[:, class_id]

 

 

# ==========================================================

# 6. CALCULATE GRADIENT

# ==========================================================

 

# Find how strongly each CNN feature affects the prediction

gradient = tape.gradient(score, features)

 

 

# ==========================================================

# 7. CALCULATE IMPORTANCE

# ==========================================================

 

# Find the average importance of each feature

importance = tf.reduce_mean(

    gradient,

    axis=(1, 2)

)

 

 

# ==========================================================

# 8. CREATE HEATMAP

# ==========================================================

 

# Remove batch dimension

features = features[0]

 

# Remove batch dimension from importance

importance = importance[0]

 

# Multiply features by their importance

heatmap = tf.reduce_sum(

    features * importance,

    axis=-1

)

 

# Remove negative values

heatmap = tf.maximum(heatmap, 0)

 

# Normalize values between 0 and 1

heatmap = heatmap / tf.reduce_max(heatmap)

 

 

# ==========================================================

# 9. DISPLAY ORIGINAL IMAGE

# ==========================================================

 

plt.imshow(

    tf.keras.utils.load_img(

        "cat.jpg",

        target_size=(224, 224)

    )

)

 

plt.title("Original Image")

plt.axis("off")

plt.show()

 

 

# ==========================================================

# 10. DISPLAY EXPLANATION

# ==========================================================

 

# Display the heatmap

# Red/Yellow = important area

# Blue = less important area

plt.imshow(heatmap, cmap="jet")

 

plt.title("Model Explainability")

plt.axis("off")

plt.show()

