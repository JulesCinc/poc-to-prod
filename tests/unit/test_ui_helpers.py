"""Pure helpers of streamlit_app/ui.py."""

import pandas as pd
import pytest

from streamlit_app import ui


def test_hp_color():
    assert ui.hp_color(0.9) == "#38b838"
    assert ui.hp_color(0.3) == "#e8c020"
    assert ui.hp_color(0.1) == "#e03030"


@pytest.mark.parametrize(
    "cell, expected",
    [
        ("python, json", ["python", "json"]),
        ("Python;JSON", ["python", "json"]),
        ("c# | .net", ["c#", ".net"]),
        (None, []),
    ],
)
def test_parse_tags(cell, expected):
    assert ui.parse_tags(cell) == expected


def test_group_long_format():
    df = pd.DataFrame(
        {"post_id": [1, 1, 2], "tag_name": ["b", "a", "c"], "tag_position": [1, 0, 0], "title": ["t1", "t1", "t2"]}
    )
    out = ui.group_long_format(df)
    assert out["title"].tolist() == ["t1", "t2"]
    assert out["true_tags"].tolist() == [["a", "b"], ["c"]]


def test_read_wide_format_with_bom_and_semicolons():
    data = '﻿question;tag1;tag2;tag3\n"a; b";Python; json;\nc;java;java;\nd;;;\n'.encode()
    out = ui.to_examples(ui.read_csv_any(data))
    assert out["title"].tolist() == ["a; b", "c"]  # the untagged row is dropped
    assert out["true_tags"].tolist() == [["python", "json"], ["java"]]  # normalised, deduplicated


def test_read_long_format_with_commas():
    data = b"post_id,tag_name,tag_position,title\n1,b,1,t1\n1,a,0,t1\n2,,0,t2\n"
    out = ui.to_examples(ui.read_csv_any(data))
    assert out["title"].tolist() == ["t1"]
    assert out["true_tags"].tolist() == [["a", "b"]]


def test_unknown_format():
    assert ui.to_examples(ui.read_csv_any(b"title,whatever\nx,y\n")) is None


def test_evaluate():
    true = [["python", "json"], ["java"], ["unknown-tag"]]
    pred = [["python"], ["java", "android"], ["php"]]
    s = ui.evaluate(true, pred, known_tags=["python", "json", "java", "android", "php"])
    # tp = python, java (2); fp = android, php (2); fn = json (1); unknown-tag ignored
    assert s["precision"] == pytest.approx(2 / 4)
    assert s["recall"] == pytest.approx(2 / 3)
    assert s["f1"] == pytest.approx(2 * 0.5 * (2 / 3) / (0.5 + 2 / 3))
    assert s["exact_match"] == pytest.approx(0)  # third row: {} (unknown ignored) != {php}


def test_dataset_examples():
    df = ui.load_dataset()
    assert df is not None and {"title", "true_tags"} <= set(df.columns)
    assert len(ui.random_examples(5, seed=0)) == 5
