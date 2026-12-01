import re
import sqlite3


class SQLValidator:

    MAX_QUERY_LENGTH = 10000

    @staticmethod
    def validate(query):

        if not isinstance(query, str) or not query.strip():
            return False, "Empty SQL query."

        query = query.strip()

        if len(query) > SQLValidator.MAX_QUERY_LENGTH:
            return False, "SQL query is too long."

        if not re.match(r"^SELECT\b", query, re.I):
            return False, "Only SELECT queries are allowed."

        statement = query.rstrip(";").strip()

        if ";" in statement:
            return False, "Multiple statements are not allowed."

        if "--" in statement or "/*" in statement:
            return False, "SQL comments are not allowed."

        if not sqlite3.complete_statement(statement + ";"):
            return False, "Incomplete SQL statement."

        return True, "Preliminary validation passed."