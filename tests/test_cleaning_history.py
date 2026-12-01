
import pandas as pd

from src.cleaning_history import CleaningHistory


def test_cleaning_history():

    df = pd.DataFrame({
        "Name": ["Rahul", "Priya", "Rahul"],
        "Age": [22, None, 22]
    })

    history = CleaningHistory(df)

    cleaned = df.drop_duplicates()

    history.add_step(cleaned, "Remove duplicates")

    filled = cleaned.fillna({"Age": 22})

    history.add_step(filled, "Fill missing values")

    assert len(history.current()) == 2
    assert history.current().isna().sum().sum() == 0

    print("\nCleaning History:")
    print(pd.DataFrame(history.get_history()))

    restored = history.undo()
    assert restored.isna().sum().sum() == 1

    print("\nUndo successful!")

    restored = history.redo()
    assert restored.isna().sum().sum() == 0

    print("Redo successful!")

    restored = history.reset()
    assert restored.equals(df)
    assert len(history.get_history()) == 0

    print("Reset successful!")
    print("All cleaning history tests passed!")


def test_history_limits():

    df = pd.DataFrame({"Value": [1]})

    history = CleaningHistory(df, max_steps=2)

    for i in range(2, 5):
        history.add_step(
            pd.DataFrame({"Value": [i]}),
            f"Update {i}"
        )

    assert len(history.get_history()) == 2

    history.undo()

    history.add_step(
        pd.DataFrame({"Value": [10]}),
        "New operation"
    )

    assert not history.can_redo()

    current = history.current()
    current.loc[0, "Value"] = 999

    assert history.current().iloc[0, 0] == 10
    assert history.reset().equals(df)

    print("\nHistory limit and isolation tests passed!")
