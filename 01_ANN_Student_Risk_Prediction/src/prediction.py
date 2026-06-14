import tensorflow as tf
import pandas as pd


def predict_student_risk():

    print("\nStarting ANN Prediction")

    model = tf.keras.models.load_model(
        "models/student_risk_ann_model.h5"
    )

    new_student = pd.DataFrame(
        {
            "city": [0],
            "course_name": [1],
            "study_hours_per_day": [2],
            "attendance_percentage": [50],
            "assignment_score": [45],
            "quiz_score": [40],
            "doubt_sessions_attended": [2],
            "mentor_calls": [1],
            "parent_interaction_score": [3],
            "app_usage_hours": [30],
            "previous_exam_score": [45],
            "current_exam_score": [42]
        }
    )

    prediction = model.predict(new_student)

    predicted_class = prediction.argmax(axis=1)[0]

    if predicted_class == 0:
        result = "Low Risk Student"
    elif predicted_class == 1:
        result = "Medium Risk Student"
    else:
        result = "High Risk Student"

    print("Prediction:", predicted_class)
    print("Result:", result)