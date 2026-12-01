import pandas as pd
import pytest

from src.sql_engine import SQLEngine
from src.agent_engine import AgentEngine
from src.llm_text_to_sql import LLMTextToSQL


@pytest.fixture
def df():
    return pd.DataFrame({
        "Department": ["IT", "HR", "IT"],
        "Salary": [25000, 35000, 45000],
        "Employee": ["Test_A", "Test_B", "Test_C"]
    })


@pytest.fixture
def engine(df):
    db = SQLEngine()
    db.load_dataset(df)

    yield db

    db.close()


# Database-level security tests

@pytest.mark.parametrize("query", [
    "DELETE FROM dataset",
    "DROP TABLE dataset",
    "UPDATE dataset SET Salary = 0",
    "INSERT INTO dataset VALUES ('IT', 0, 'Test')",
    "CREATE TABLE unauthorized (id INTEGER)",
    "SELECT * FROM sqlite_master",
    "PRAGMA table_info(dataset)"
])
def test_block_unauthorized_queries(engine, query):

    with pytest.raises(pd.errors.DatabaseError):
        engine.execute_query(query)


def test_dataset_integrity(engine):

    with pytest.raises(pd.errors.DatabaseError):
        engine.execute_query("DELETE FROM dataset")

    result = engine.execute_query(
        "SELECT COUNT(*) FROM dataset"
    )

    assert result.iloc[0, 0] == 3


def test_valid_aggregation(engine):

    result = engine.execute_query(
        "SELECT AVG(Salary) FROM dataset"
    )

    assert result.iloc[0, 0] == 35000


def test_valid_grouping(engine):

    result = engine.execute_query(
        "SELECT Department, AVG(Salary) "
        "FROM dataset GROUP BY Department"
    )

    assert len(result) == 2


# Privacy testing

class RecordingProvider:

    def __init__(self):
        self.calls = 0
        self.prompt = ""

    def is_available(self):
        return True

    def generate(self, prompt, system_prompt=None):
        self.calls += 1
        self.prompt = prompt

        return "SELECT AVG(Salary) FROM dataset"


def test_no_external_call_in_default_mode(df):

    provider = RecordingProvider()

    agent = AgentEngine(
        df,
        use_llm=False,
        provider=provider
    )

    result = agent.ask("What is the average Salary?")

    assert result["status"] == "success"
    assert provider.calls == 0


def test_schema_shared_with_llm(df):

    provider = RecordingProvider()
    engine = LLMTextToSQL(df, provider)

    engine.generate_sql("Average Salary")

    assert "Salary" in provider.prompt
    assert "Department" in provider.prompt
    assert "Employee" in provider.prompt


def test_dataset_values_not_shared(df):

    provider = RecordingProvider()
    engine = LLMTextToSQL(df, provider)

    engine.generate_sql("Average Salary")

    for value in [
        "Test_A", "Test_B", "Test_C",
        "25000", "35000", "45000"
    ]:
        assert value not in provider.prompt


def test_empty_question_no_api_call(df):

    provider = RecordingProvider()

    agent = AgentEngine(
        df,
        use_llm=True,
        provider=provider
    )

    result = agent.ask("")

    assert result["status"] == "error"
    assert provider.calls == 0


def test_result_limit():

    df = pd.DataFrame({
        "Salary": range(6000)
    })

    class LargeResultProvider(RecordingProvider):

        def generate(self, prompt, system_prompt=None):
            return "SELECT * FROM dataset"

    agent = AgentEngine(
        df,
        use_llm=True,
        provider=LargeResultProvider()
    )

    result = agent.ask("Show all records")

    assert result["status"] == "success"
    assert len(result["result"]) == 5000