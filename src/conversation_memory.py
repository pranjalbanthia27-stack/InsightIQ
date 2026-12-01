import re

from src.text_to_sql import TextToSQL


class ConversationMemory:

    def __init__(self, df):
        self.converter = TextToSQL(df)

    def resolve(self, question, previous_question=""):

        q = self.converter.normalize(question)

        operations = {
            "average": "average",
            "mean": "average",
            "maximum": "maximum",
            "highest": "maximum",
            "minimum": "minimum",
            "lowest": "minimum",
            "total": "total",
            "sum": "total"
        }

        # Recognize supported follow-up questions
        match = re.fullmatch(
            r"(?:and |what about |how about |"
            r"what is )?(?:the )?"
            r"(average|mean|maximum|highest|"
            r"minimum|lowest|total|sum)",
            q
        )

        if not match or not previous_question:
            return question

        columns = self.converter.find_columns(
            previous_question,
            self.converter.numeric_columns
        )

        if len(columns) != 1:
            return question

        # Do not silently discard grouped context
        groups = self.converter.find_columns(
            previous_question,
            [
                c for c in self.converter.columns
                if c not in columns
            ]
        )

        if groups:
            return question

        try:
            self.converter.generate_sql(
                previous_question
            )
        except ValueError:
            return question

        operation = operations[match.group(1)]

        return f"{operation} {columns[0]}"