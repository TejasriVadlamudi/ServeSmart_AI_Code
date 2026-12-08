import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))
from app import answer_manager_query


def test_panda_peak_hours_question_returns_hour_summary():
    sales = pd.DataFrame(
        {
            "Location": ["Panda Express", "Panda Express", "Einstein's"],
            "Hour": [12, 13, 12],
            "Quantity": [20, 30, 100],
            "Item": ["Rice", "Chicken", "Bagel"],
            "Weekday": ["Monday", "Monday", "Monday"],
        }
    )
    result = answer_manager_query("What are the peak hours at Panda's?", sales)
    assert list(result.columns) == ["Hour of day", "Units sold"]
    assert result.iloc[0].to_dict() == {"Hour of day": 13, "Units sold": 30}
