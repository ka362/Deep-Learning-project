from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix


def evaluate_model(y_test, predictions):

    print("\nClassification Report")

    print(
        classification_report(
            y_test,
            predictions
        )
    )

    print("\nConfusion Matrix")

    print(
        confusion_matrix(
            y_test,
            predictions
        )
    )