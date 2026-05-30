import pandas as pd
from sklearn.preprocessing import LabelEncoder
from pathlib import Path

def preprocess_data(
    input_path: str,
    output_path: str
):
    input_path = Path(input_path)
    output_path = Path(output_path)

    df = pd.read_csv(input_path)

    # Mengatur missing values
    num_cols = df.select_dtypes(include=["int64", "float64"]).columns
    cat_cols = df.select_dtypes(include=["object", "bool"]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    #  Menangani outlier sederhana
    if "Study Hours" in df.columns:
        df["Study Hours"] = df["Study Hours"].clip(lower=0, upper=10)

    if "Attendance (%)" in df.columns:
        df["Attendance (%)"] = df["Attendance (%)"].clip(lower=0, upper=100)

    encoder = LabelEncoder()

    for col in ["Gender", "ParentalSupport", "Online Classes Taken"]:
        if col in df.columns:
            df[col] = encoder.fit_transform(df[col])

    drop_cols = ["StudentID", "Name"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Preprocessing selesai. Dataset disimpan ke: {output_path}")
    return df


if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent
    PROJECT_DIR = BASE_DIR.parent
    INPUT_PATH = PROJECT_DIR / "student_raw" / "student_performance_updated_1000.csv"
    OUTPUT_PATH = BASE_DIR / "student_performance_preprocessing" / "student_performance_clean.csv"

    preprocess_data(INPUT_PATH, OUTPUT_PATH)
