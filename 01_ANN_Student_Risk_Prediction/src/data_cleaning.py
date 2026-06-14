def clean_data(df):
    print("\nStarting data cleaning")

    df = df.drop_duplicates()
    df = df.fillna(0)

    df["student_name"] = df["student_name"].str.strip()
    df["city"] = df["city"].str.strip()
    df["course_name"] = df["course_name"].str.strip()

    df.to_csv("data/cleaned/student_risk_cleaned_data.csv", index=False)

    print("Data cleaning completed")
    return df