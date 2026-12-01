import re
import pandas as pd


class TextToSQL:

    def __init__(self, df):
        self.columns = [str(c) for c in df.columns]

        self.numeric_columns = [
            str(c) for c in df.select_dtypes(
                include="number"
            ).columns
        ]

    @staticmethod
    def quote(column):
        return '"' + column.replace('"', '""') + '"'

    @staticmethod
    def normalize(text):
        return re.sub(
            r"[\W_]+", " ", text.lower()
        ).strip()

    def find_columns(self, question, columns):
        q = self.normalize(question)
        matches = []

        for col in columns:
            name = self.normalize(col)

            if name and re.search(
                r"\b" + re.escape(name) + r"\b", q
            ):
                matches.append(col)

        if matches:
            return matches

        # Allow short names such as salary
        # for a column named Monthly Salary.
        for col in columns:
            words = self.normalize(col).split()

            if any(
                len(w) > 2 and
                re.search(r"\b" + re.escape(w) + r"\b", q)
                for w in words
            ):
                matches.append(col)

        return matches

    def generate_sql(self, question):

        q = self.normalize(question)

        if not q:
            raise ValueError("Please enter a question.")

        if re.search(
            r"\b(delete|drop|update|insert|alter|truncate)\b",
            q
        ):
            raise ValueError("Only read-only queries are allowed.")

        preview = re.fullmatch(
            r"(?:show|display|view) (?:the )?"
            r"(?:first )?(\d+) (?:rows|records)",
            q
        )

        if preview:
            limit = min(int(preview.group(1)), 5000)
            return f"SELECT * FROM dataset LIMIT {limit};"

        if re.fullmatch(
            r"(?:how many|count|total number of) "
            r"(?:rows|records)(?: are there)?",
            q
        ):
            return "SELECT COUNT(*) AS total FROM dataset;"

        operations = {
            "average": "AVG",
            "mean": "AVG",
            "sum": "SUM",
            "total": "SUM",
            "maximum": "MAX",
            "highest": "MAX",
            "minimum": "MIN",
            "lowest": "MIN"
        }

        functions = [
            function
            for word, function in operations.items()
            if re.search(r"\b" + word + r"\b", q)
        ]

        if not functions:
            raise ValueError("Unsupported question.")

        function = functions[0]

        if "AVG" in functions:
            function = "AVG"

        numeric = self.find_columns(
            q, self.numeric_columns
        )

        if len(numeric) != 1:
            raise ValueError(
                "Please specify one numerical column."
            )

        target = self.quote(numeric[0])

        groups = self.find_columns(
            q,
            [c for c in self.columns if c not in numeric]
        )

        if len(groups) > 1:
            raise ValueError(
                "Please specify one grouping column."
            )

        # Reject unsupported filters and conditions.
        if re.search(
            r"\b(where|above|below|between|greater|"
            r"less|excluding|except|only|without|"
            r"before|after|during|over|under|not|and|or)\b",
            q
        ):
            raise ValueError(
                "This condition is not supported yet."
            )

        # Validate the supported question structure.
        metric_names = {
            self.normalize(numeric[0]),
            *self.normalize(numeric[0]).split()
        }

        group_names = set()

        if groups:
            group_names = {
                self.normalize(groups[0]),
                *self.normalize(groups[0]).split()
            }

        allowed = {
            "what", "is", "the", "of", "show",
            "calculate", "find", "which", "has",
            "have", "by", "per", "each", "for",
            "in", "a", "an"
        }

        allowed.update(operations)

        for name in metric_names | group_names:
            allowed.update(name.split())

        if any(word not in allowed for word in q.split()):
            raise ValueError(
                "Please use a supported question format."
            )

        expression = f"{function}({target})"

        if groups:
            group = self.quote(groups[0])

            sql = (
                f"SELECT {group}, "
                f"{expression} AS result "
                f"FROM dataset GROUP BY {group}"
            )

            if "highest" in q or "maximum" in q:
                sql += " ORDER BY result DESC LIMIT 1"

            elif "lowest" in q or "minimum" in q:
                sql += " ORDER BY result ASC LIMIT 1"

            return sql + ";"

        return (
            f"SELECT {expression} AS result "
            "FROM dataset;"
        )