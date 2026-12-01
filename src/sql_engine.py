import sqlite3
import pandas as pd


class SQLEngine:

    def __init__(self):
        self.conn = sqlite3.connect(":memory:")

    def load_dataset(self, df):
        self.conn.execute("PRAGMA query_only = OFF")
        try:
            df.to_sql(
                "dataset",
                self.conn,
                if_exists="replace",
                index=False
            )
        finally:
            self.conn.execute("PRAGMA query_only = ON")

    def get_schema(self):
        return pd.read_sql_query(
            "PRAGMA table_info(dataset)", self.conn
        )

    def get_row_count(self):
        return self.conn.execute(
            "SELECT COUNT(*) FROM dataset"
        ).fetchone()[0]

    def execute_query(self, query):

        def authorize(action, arg1, arg2, db, source):

            if action == sqlite3.SQLITE_READ:
                if arg1 == "dataset" and db in ("main", None):
                    return sqlite3.SQLITE_OK

                return sqlite3.SQLITE_DENY

            if action == sqlite3.SQLITE_FUNCTION:
                allowed_functions = {
                    "avg", "sum", "count", "min", "max",
                    "total", "round", "abs", "lower",
                    "upper", "length", "substr",
                    "coalesce", "ifnull", "nullif",
                    "date", "strftime", "trim",
                    "replace", "typeof", "cast",
                    "like", "glob", "group_concat"
                }

                if (arg2 or "").lower() in allowed_functions:
                    return sqlite3.SQLITE_OK

                return sqlite3.SQLITE_DENY

            if action == sqlite3.SQLITE_SELECT:
                return sqlite3.SQLITE_OK

            return sqlite3.SQLITE_DENY

        self.conn.set_authorizer(authorize)

        try:
            return pd.read_sql_query(query, self.conn)
        finally:
            self.conn.set_authorizer(None)

    def close(self):
        self.conn.close()