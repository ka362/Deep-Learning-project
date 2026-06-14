import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical


def train_ann_model(X_train, X_test, y_train, y_test):

    y_train_encoded = to_categorical(y_train)
    y_test_encoded = to_categorical(y_test)

    model = Sequential()

    model.add(Dense(64, activation="relu", input_shape=(X_train.shape[1],)))
    model.add(Dense(32, activation="relu"))
    model.add(Dense(3, activation="softmax"))

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(
        X_train,
        y_train_encoded,
        epochs=20,
        batch_size=4,
        verbose=1
    )

    loss, accuracy = model.evaluate(
        X_test,
        y_test_encoded,
        verbose=0
    )

    print("\nANN Accuracy:", accuracy)

    model.save("models/student_risk_ann_model.h5")

    return model