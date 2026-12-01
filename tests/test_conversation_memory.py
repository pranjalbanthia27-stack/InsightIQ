import pandas as pd
import pytest

from src.conversation_memory import ConversationMemory
from src.agent_engine import AgentEngine


@pytest.fixture
def df():
    return pd.DataFrame({
        "Salary": [25000, 35000, 45000],
        "Experience": [2, 5, 8],
        "Department": ["IT", "HR", "IT"]
    })


@pytest.fixture
def memory(df):
    return ConversationMemory(df)


def test_maximum_followup(memory):
    assert memory.resolve(
        "What about the maximum?",
        "Average Salary"
    ) == "maximum Salary"


def test_minimum_followup(memory):
    assert memory.resolve(
        "And the minimum?",
        "Average Salary"
    ) == "minimum Salary"


def test_total_followup(memory):
    assert memory.resolve(
        "What about the total?",
        "Average Salary"
    ) == "total Salary"


def test_context_switching(memory):
    assert memory.resolve(
        "What about the maximum?",
        "Average Experience"
    ) == "maximum Experience"


def test_salary_execution(df, memory):
    question = memory.resolve(
        "What about the maximum?",
        "Average Salary"
    )
    result = AgentEngine(df).ask(question)

    assert result["status"] == "success"
    assert result["result"].iloc[0, 0] == 45000


def test_experience_execution(df, memory):
    question = memory.resolve(
        "What about the maximum?",
        "Average Experience"
    )
    result = AgentEngine(df).ask(question)

    assert result["status"] == "success"
    assert result["result"].iloc[0, 0] == 8