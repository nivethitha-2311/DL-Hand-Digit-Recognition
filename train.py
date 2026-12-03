import tensorflow as tf

import mlflow

 

# Load MNIST dataset

(x_train, y_train), (x_test, y_test) = (

    tf.keras.datasets.mnist.load_data()

)

 

# Normalize images

x_train = x_train / 255.0

x_test = x_test / 255.0

 

# CNN requires a channel dimension

x_train = x_train[..., None]

x_test = x_test[..., None]

 

# Create CNN model

model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(28, 28, 1)),

 

    tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),

    tf.keras.layers.MaxPooling2D((2, 2)),

 

    tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),

    tf.keras.layers.MaxPooling2D((2, 2)),

 

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(64, activation="relu"),

    tf.keras.layers.Dense(10, activation="softmax")

])

 

model.compile(

    optimizer="adam",

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)

 

# MLflow tracking

mlflow.set_experiment("CNN Digit Recognition")

 

with mlflow.start_run():

    mlflow.log_param("model", "CNN")

    mlflow.log_param("epochs", 5)

 

    model.fit(x_train, y_train, epochs=5)

 

    loss, accuracy = model.evaluate(x_test, y_test)

 

    mlflow.log_metric("accuracy", float(accuracy))

    mlflow.log_metric("loss", float(loss))

 

    model.save("digit_model.keras")

 

print("Model trained successfully!")

print("Test accuracy:", accuracy)