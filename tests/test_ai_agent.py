import pandas as pd
import pytest

from src.context_engine import ContextEngine
from src.rag_engine import RAGEngine
from src.text_to_sql import TextToSQL
from src.agent_engine import AgentEngine


@pytest.fixture
def df():
    return pd.DataFrame({
        "Department": ["IT", "HR", "IT"],
        "Salary": [25000, 35000, 45000]
    })


def test_context_rows(df):
    assert ContextEngine(df).get_overview()["rows"] == 3


def test_context_columns(df):
    assert ContextEngine(df).get_overview()["columns"] == 2


def test_missing_values(df):
    assert ContextEngine(df).get_overview()["missing_values"] == 0


def test_context_schema(df):
    assert "Salary" in ContextEngine(df).get_schema()


def test_rag_retrieval(df):
    context = ContextEngine(df).generate_context()
    rag = RAGEngine(context)
    assert "Salary" in rag.get_relevant_context("average salary")


def test_empty_rag():
    assert RAGEngine([]).retrieve("salary") == []


def test_average_sql(df):
    sql = TextToSQL(df).generate_sql("Average salary")
    assert 'AVG("Salary")' in sql


def test_sum_sql(df):
    sql = TextToSQL(df).generate_sql("Total salary")
    assert 'SUM("Salary")' in sql


def test_group_sql(df):
    sql = TextToSQL(df).generate_sql(
        "Average salary by department"
    )
    assert 'GROUP BY "Department"' in sql


def test_highest_sql(df):
    sql = TextToSQL(df).generate_sql(
        "Which department has the highest average salary?"
    )
    assert "ORDER BY result DESC LIMIT 1" in sql


def test_unsafe_question(df):
    with pytest.raises(ValueError):
        TextToSQL(df).generate_sql("DELETE FROM dataset")


def test_empty_question(df):
    with pytest.raises(ValueError):
        TextToSQL(df).generate_sql("")


def test_agent_average(df):
    response = AgentEngine(df).ask("Average salary")
    assert response["status"] == "success"
    assert response["result"].iloc[0, 0] == 35000


def test_agent_count(df):
    response = AgentEngine(df).ask("How many rows are there?")
    assert response["status"] == "success"
    assert response["result"].iloc[0, 0] == 3


def test_agent_preview(df):
    response = AgentEngine(df).ask("Show first 2 records")
    assert response["status"] == "success"
    assert len(response["result"]) == 2


def test_agent_unsupported(df):
    response = AgentEngine(df).ask("Tell me a joke")
    assert response["status"] == "unsupported"


def test_agent_api_free(df):
    response = AgentEngine(df).ask("Average salary")
    assert response["mode"] == "API-free"


def test_agent_grouped_results(df):
    response = AgentEngine(df).ask(
        "Average salary by department"
    )
    assert response["status"] == "success"
    assert len(response["result"]) == 2
    assert all(response["result"]["result"] == 35000)