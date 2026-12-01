import pandas as pd
from time import monotonic

from src.context_engine import ContextEngine
from src.rag_engine import RAGEngine
from src.text_to_sql import TextToSQL
from src.sql_engine import SQLEngine
from src.llm_text_to_sql import LLMTextToSQL
from src.sql_validator import SQLValidator


class AgentEngine:

    def __init__(self, df, use_llm=False, provider=None):
        self.df = df
        self.context = ContextEngine(df)
        self.rag = RAGEngine(
            self.context.generate_context()
        )
        self.text_to_sql = TextToSQL(df)
        self.use_llm = use_llm

        self.llm_sql = (
            LLMTextToSQL(df, provider)
            if use_llm else None
        )

    def generate_answer(self, result):

        if result.empty:
            return "No matching records were found."

        if result.shape == (1, 1):
            value = result.iloc[0, 0]

            if pd.isna(value):
                return "No valid value was found."

            return f"The calculated result is {value}."

        return (
            f"The query returned {len(result)} rows "
            f"and {len(result.columns)} columns."
        )

    def execute_sql(self, sql, question, context, mode):

        engine = SQLEngine()

        try:
            engine.load_dataset(self.df)

            start = monotonic()
            deadline = start + 5

            engine.conn.set_progress_handler(
                lambda: int(monotonic() > deadline),
                1000
            )

            clean_sql = sql.strip().rstrip(";")

            result = engine.execute_query(
                f"SELECT * FROM ({clean_sql}) LIMIT 5000"
            )

            return {
                "status": "success",
                "question": question,
                "sql": sql,
                "answer": self.generate_answer(result),
                "result": result,
                "context": context,
                "execution_time": monotonic() - start,
                "mode": mode
            }

        except Exception:
            return {
                "status": "error",
                "answer": "Unable to execute the query.",
                "sql": sql,
                "context": context
            }

        finally:
            engine.conn.set_progress_handler(None, 0)
            engine.close()

    def ask(self, question):

        if not question.strip():
            return {
                "status": "error",
                "answer": "Please enter a question."
            }

        context = self.rag.get_relevant_context(question)

        # Optional LLM mode
        if self.use_llm and self.llm_sql is not None:

            try:
                sql = self.llm_sql.generate_sql(question)

                if sql:
                    valid, _ = SQLValidator.validate(sql)

                    if valid:
                        response = self.execute_sql(
                            sql, question, context, "LLM"
                        )

                        if response["status"] == "success":
                            return response

            except Exception:
                pass

        # Existing API-free fallback
        try:
            sql = self.text_to_sql.generate_sql(question)

        except ValueError as e:
            return {
                "status": "unsupported",
                "answer": str(e),
                "context": context
            }

        return self.execute_sql(
            sql, question, context, "API-free"
        )