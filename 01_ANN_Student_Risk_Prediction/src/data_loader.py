import pandas as pd


def load_data(file_path):
    try:
        df = pd.read_csv(file_path)

        print("\nDataset loaded successfully")
        print("\nFirst 5 rows:")
        print(df.head())

        print("\nShape:")
        print(df.shape)

        print("\nColumns:")
        print(df.columns.tolist())

        return df

    except Exception as error:
        print("Error while loading data:", error)
        return None