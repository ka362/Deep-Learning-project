import requests

url = "http://127.0.0.1:8000/predict"

payload = {
    "city": 0,
    "course_name": 1,
    "study_hours_per_day": 2,
    "attendance_percentage": 50,
    "assignment_score": 45,
    "quiz_score": 40,
    "doubt_sessions_attended": 2,
    "mentor_calls": 1,
    "parent_interaction_score": 3,
    "app_usage_hours": 30,
    "previous_exam_score": 45,
    "current_exam_score": 42
}

response = requests.post(
    url,
    json=payload
)

print(response.json())