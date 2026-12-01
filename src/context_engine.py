import pandas as pd


class ContextEngine:

    def __init__(self, df):
        self.df = df

    def get_overview(self):
        return {
            "rows": len(self.df),
            "columns": len(self.df.columns),
            "missing_values": int(
                self.df.isna().sum().sum()
            ),
            "duplicate_rows": int(
                self.df.duplicated().sum()
            )
        }

    def get_column_details(self):
        details = []

        for col in self.df.columns:
            series = self.df[col]

            info = {
                "name": str(col),
                "dtype": str(series.dtype),
                "missing": int(series.isna().sum()),
                "unique": int(series.nunique())
            }

            if pd.api.types.is_numeric_dtype(series):
                info["type"] = "numerical"

                if series.notna().any():
                    info.update({
                        "min": float(series.min()),
                        "max": float(series.max()),
                        "mean": float(series.mean()),
                        "median": float(series.median())
                    })
            else:
                info["type"] = "categorical"

            details.append(info)

        return details

    def get_schema(self):
        return "\n".join(
            f"{col}: {self.df[col].dtype}"
            for col in self.df.columns
        )

    def generate_context(self):
        overview = self.get_overview()

        documents = [
            f"Dataset contains {overview['rows']} rows "
            f"and {overview['columns']} columns.",

            f"Total missing values: "
            f"{overview['missing_values']}.",

            f"Duplicate rows: "
            f"{overview['duplicate_rows']}."
        ]

        for info in self.get_column_details():
            text = (
                f"Column {info['name']} is "
                f"{info['type']} with data type "
                f"{info['dtype']}. "
                f"Missing values: {info['missing']}. "
                f"Unique values: {info['unique']}."
            )

            if "mean" in info:
                text += (
                    f" Minimum: {info['min']:.2f}."
                    f" Maximum: {info['max']:.2f}."
                    f" Mean: {info['mean']:.2f}."
                    f" Median: {info['median']:.2f}."
                )

            documents.append(text)

        return documents