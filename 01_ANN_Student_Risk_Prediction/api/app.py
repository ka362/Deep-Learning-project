from fastapi import FastAPI
from pydantic import BaseModel
import tensorflow as tf
import pandas as pd

app = FastAPI()

model = tf.keras.models.load_model(
    "models/student_risk_ann_model.h5"
)


class StudentData(BaseModel):

    city: int
    course_name: int
    study_hours_per_day: int
    attendance_percentage: int
    assignment_score: int
    quiz_score: int
    doubt_sessions_attended: int
    mentor_calls: int
    parent_interaction_score: int
    app_usage_hours: int
    previous_exam_score: int
    current_exam_score: int


@app.get("/")
def home():

    return {
        "message": "Student Risk Prediction API Running"
    }


@app.post("/predict")
def predict_risk(data: StudentData):

    input_df = pd.DataFrame([data.dict()])

    prediction = model.predict(input_df)

    predicted_class = prediction.argmax(axis=1)[0]

    if predicted_class == 0:
        result = "Low Risk Student"

    elif predicted_class == 1:
        result = "Medium Risk Student"

    else:
        result = "High Risk Student"

    return {
        "prediction": int(predicted_class),
        "result": result
    }