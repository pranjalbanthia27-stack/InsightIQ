import pandas as pd
import pytest

from src.agent_engine import AgentEngine
from src.sql_validator import SQLValidator
from src.llm_text_to_sql import LLMTextToSQL


@pytest.fixture
def df():
    return pd.DataFrame({
        "Department": ["IT", "HR", "IT"],
        "Salary": [25000, 35000, 45000],
        "Experience": [2, 5, 8]
    })


class MockProvider:

    def __init__(self, response=None, available=True):
        self.response = response
        self.available = available
        self.calls = 0

    def is_available(self):
        return self.available

    def generate(self, prompt, system_prompt=None):
        self.calls += 1
        return self.response


# LLM Text-to-SQL tests

def test_llm_schema(df):
    engine = LLMTextToSQL(df, MockProvider())
    assert len(engine.get_schema()) == 3


def test_llm_unavailable(df):
    provider = MockProvider(available=False)
    engine = LLMTextToSQL(df, provider)
    assert engine.generate_sql("Average Salary") is None
    assert provider.calls == 0


def test_llm_valid_sql(df):
    provider = MockProvider(
        "SELECT AVG(Salary) FROM dataset"
    )
    engine = LLMTextToSQL(df, provider)
    assert engine.generate_sql("Average Salary") == (
        "SELECT AVG(Salary) FROM dataset"
    )


def test_llm_empty_response(df):
    engine = LLMTextToSQL(df, MockProvider())
    assert engine.generate_sql("Average Salary") is None


def test_llm_unsupported(df):
    engine = LLMTextToSQL(
        df, MockProvider("UNSUPPORTED")
    )
    assert engine.generate_sql("Unknown question") is None


def test_llm_markdown_sql(df):
    provider = MockProvider(
        "```sql\nSELECT * FROM dataset\n```"
    )
    engine = LLMTextToSQL(df, provider)
    assert engine.generate_sql("Show records") == (
        "SELECT * FROM dataset"
    )


# SQL validator tests

@pytest.mark.parametrize("query", [
    "SELECT * FROM dataset",
    "SELECT COUNT(*) FROM dataset",
    "SELECT AVG(Salary) FROM dataset",
    "SELECT MAX(Salary) FROM dataset"
])
def test_valid_sql(query):
    valid, _ = SQLValidator.validate(query)
    assert valid


@pytest.mark.parametrize("query", [
    "",
    None,
    "DELETE FROM dataset",
    "DROP TABLE dataset",
    "UPDATE dataset SET Salary = 0",
    "INSERT INTO dataset VALUES (1)",
    "SELECT * FROM dataset; SELECT 1",
    "SELECT * FROM dataset -- comment",
    "SELECT " + "1" * 10001
])
def test_invalid_sql(query):
    valid, _ = SQLValidator.validate(query)
    assert not valid


# Hybrid agent tests

def test_default_api_free(df):
    provider = MockProvider()
    agent = AgentEngine(df, provider=provider)
    result = agent.ask("What is the average Salary?")
    assert result["status"] == "success"
    assert result["mode"] == "API-free"
    assert provider.calls == 0


def test_hybrid_llm_success(df):
    provider = MockProvider(
        "SELECT AVG(Salary) FROM dataset"
    )
    agent = AgentEngine(
        df, use_llm=True, provider=provider
    )
    result = agent.ask("What is the average Salary?")
    assert result["status"] == "success"
    assert result["mode"] == "LLM"
    assert result["result"].iloc[0, 0] == 35000


def test_hybrid_unavailable_fallback(df):
    provider = MockProvider(available=False)
    agent = AgentEngine(
        df, use_llm=True, provider=provider
    )
    result = agent.ask("What is the average Salary?")
    assert result["mode"] == "API-free"


def test_hybrid_empty_fallback(df):
    agent = AgentEngine(
        df, use_llm=True, provider=MockProvider()
    )
    result = agent.ask("What is the average Salary?")
    assert result["mode"] == "API-free"


def test_hybrid_invalid_sql_fallback(df):
    provider = MockProvider("DELETE FROM dataset")
    agent = AgentEngine(
        df, use_llm=True, provider=provider
    )
    result = agent.ask("What is the average Salary?")
    assert result["mode"] == "API-free"


def test_hybrid_execution_failure(df):
    provider = MockProvider(
        "SELECT Salary FROM nonexistent_table"
    )
    agent = AgentEngine(
        df, use_llm=True, provider=provider
    )
    result = agent.ask("What is the average Salary?")
    assert result["mode"] == "API-free"


def test_hybrid_provider_exception(df):

    class FailingProvider(MockProvider):
        def generate(self, prompt, system_prompt=None):
            raise RuntimeError("Simulated API failure")

    agent = AgentEngine(
        df, use_llm=True, provider=FailingProvider()
    )
    result = agent.ask("What is the average Salary?")
    assert result["mode"] == "API-free"
    assert result["status"] == "success"