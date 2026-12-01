import streamlit as st
from time import monotonic
from src.sql_engine import SQLEngine


def render_sql_dashboard(df):

    st.header("SQL Workspace")
    st.caption("Explore your dataset using SQL queries.")

    if df is None or df.empty:
        st.warning("Please upload a valid dataset.")
        return

    engine = SQLEngine()

    try:
        engine.load_dataset(df)

        st.success("SQLite database connected successfully.")

        c1, c2, c3 = st.columns(3)

        c1.metric("Table", "dataset")
        c2.metric("Rows", len(df))
        c3.metric("Columns", len(df.columns))

        with st.expander("Database Schema"):
            st.dataframe(
                engine.get_schema(),
                width="stretch",
                hide_index=True
            )

        examples = {
            "Preview Dataset":
                "SELECT * FROM dataset LIMIT 10;",
            "Count Records":
                "SELECT COUNT(*) AS total FROM dataset;",
            "View Dataset":
                "SELECT * FROM dataset LIMIT 100;"
        }

        selected = st.selectbox(
            "Example Queries",
            list(examples),
            key="sql_example"
        )

        query = st.text_area(
            "SQL Query Editor",
            value=examples[selected],
            height=150,
            key=f"sql_query_{selected}"
        )

        if st.button("Run Query", key="run_sql"):

            try:
                start = monotonic()
                deadline = start + 5

                engine.conn.set_progress_handler(
                    lambda: int(monotonic() > deadline),
                    1000
                )

                clean_query = query.strip().rstrip(";")

                result = engine.execute_query(
                    f"SELECT * FROM ({clean_query}) LIMIT 5000"
                )

                elapsed = monotonic() - start

                st.success("Query executed successfully.")

                st.caption(
                    f"{len(result)} rows | {elapsed:.3f} seconds"
                )

                st.dataframe(result, width="stretch")

                st.download_button(
                    "Download Query Results",
                    result.to_csv(index=False),
                    file_name="sql_results.csv",
                    mime="text/csv"
                )

            except Exception as e:
                st.error(f"Query failed: {e}")

            finally:
                engine.conn.set_progress_handler(None, 0)

    except Exception as e:
        st.error(f"Database error: {e}")

    finally:
        engine.close()