
from pathlib import Path
from io import BytesIO
import pandas as pd

MAX_FILE_SIZE = 20 * 1024 * 1024
MAX_ROWS = 100000
MAX_COLUMNS = 200


def load_dataset(uploaded_file):
    if uploaded_file is None:
        raise ValueError("Please upload a dataset.")

    file_type = Path(uploaded_file.name).suffix.lower()
    content = uploaded_file.getvalue()

    if len(content) > MAX_FILE_SIZE:
        raise ValueError("File size must not exceed 20 MB.")

    if file_type == ".csv":
        try:
            df = pd.read_csv(BytesIO(content))
        except UnicodeDecodeError:
            df = pd.read_csv(
                BytesIO(content), encoding="latin1"
            )

    elif file_type == ".xlsx":
        df = pd.read_excel(
            BytesIO(content), engine="openpyxl"
        )

    else:
        raise ValueError("Only CSV and XLSX files are supported.")

    if df.empty:
        raise ValueError("The uploaded dataset is empty.")

    if len(df) > MAX_ROWS:
        raise ValueError("Maximum 100,000 rows are supported.")

    if len(df.columns) > MAX_COLUMNS:
        raise ValueError("Maximum 200 columns are supported.")

    return df
