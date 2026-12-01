import pandas as pd
import pytest
from src.sql_engine import SQLEngine


@pytest.fixture
def engine():
    e = SQLEngine()
    e.load_dataset(pd.DataFrame({
        "Name": ["A", "B", "C"],
        "Salary": [25000, 35000, 45000]
    }))
    yield e
    e.close()


def test_row_count(engine):
    assert engine.get_row_count() == 3


def test_schema(engine):
    assert engine.get_schema()["name"].tolist() == [
        "Name", "Salary"
    ]


def test_select_query(engine):
    result = engine.execute_query("SELECT * FROM dataset")
    assert len(result) == 3


def test_aggregation(engine):
    result = engine.execute_query(
        "SELECT AVG(Salary) AS average FROM dataset"
    )
    assert result.iloc[0, 0] == 35000


def test_filter_query(engine):
    result = engine.execute_query(
        "SELECT * FROM dataset WHERE Salary > 30000"
    )
    assert len(result) == 2


@pytest.mark.parametrize("query", [
    "DELETE FROM dataset",
    "DROP TABLE dataset",
    "UPDATE dataset SET Salary = 0",
    "INSERT INTO dataset VALUES ('D', 50000)",
    "CREATE TABLE unauthorized (id INTEGER)",
    "PRAGMA query_only = OFF"
])
def test_block_unsafe_queries(engine, query):
    with pytest.raises(pd.errors.DatabaseError):
        engine.execute_query(query)

    assert engine.get_row_count() == 3


def test_dataset_replacement(engine):
    engine.load_dataset(pd.DataFrame({"Value": [10, 20]}))
    assert engine.get_row_count() == 2


def test_database_isolation(engine):
    other = SQLEngine()
    try:
        other.load_dataset(pd.DataFrame({"Value": [100]}))
        assert other.get_row_count() == 1
        assert engine.get_row_count() == 3
    finally:
        other.close()