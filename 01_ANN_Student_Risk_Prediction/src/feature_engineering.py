from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split


def create_features(df):
    print("\nStarting feature engineering")

    df_model = df.copy()

    encoder = LabelEncoder()

    df_model["city"] = encoder.fit_transform(df_model["city"])
    df_model["course_name"] = encoder.fit_transform(df_model["course_name"])

    X = df_model[
        [
            "city",
            "course_name",
            "study_hours_per_day",
            "attendance_percentage",
            "assignment_score",
            "quiz_score",
            "doubt_sessions_attended",
            "mentor_calls",
            "parent_interaction_score",
            "app_usage_hours",
            "previous_exam_score",
            "current_exam_score"
        ]
    ]

    y = df_model["risk_level"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print("Feature engineering completed")

    return X_train, X_test, y_train, y_test