from data_loader import load_data
from data_cleaning import clean_data
from feature_engineering import create_features
from tensorflow_keras_ann import train_ann_model
from prediction import predict_student_risk
from pytorch_ann import train_pytorch_ann


def main():
    file_path = "data/raw/student_risk_raw_data.csv"

    df = load_data(file_path)

    if df is not None:
        cleaned_df = clean_data(df)
        print("\nCleaned data preview:")
        print(cleaned_df.head())


    X_train, X_test,y_train,y_test = create_features(cleaned_df)
    model = train_ann_model(
        X_train, 
        X_test,
        y_train,
        y_test

    )

    predict_student_risk()
    train_pytorch_ann(
        X_train,
        y_train
    )
if __name__ == "__main__":
    main()