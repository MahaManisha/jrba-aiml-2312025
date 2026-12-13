import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(prep.load_raw("data/customers.csv"))


def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_clean_text():
    assert tickets.clean_text("Net NOT working!!") == "net not working"


def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.DummyClassifier(strategy="most_frequent")
    pipe = train.build_pipeline(model).fit(X_train, y_train)
    assert train.evaluate(pipe, X_test, y_test)["accuracy"] == 0.733


def test_encode_labels():
    assert ml_utils.encode_labels(["Yes", " no ", "YES", "No"]) == [1, 0, 1, 0]
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])


def test_confusion_counts():
    y_true = [0, 0, 0, 1, 1, 1, 1]
    y_pred = [0, 0, 1, 0, 0, 1, 1]
    assert ml_utils.confusion_counts(y_true, y_pred) == (2, 1, 2, 2)


def test_precision_recall():
    assert ml_utils.precision_recall([1, 1, 0, 0], [1, 0, 1, 0]) == (0.5, 0.5)
    assert ml_utils.precision_recall([1, 0], [0, 0]) == (0.0, 0.0)
    assert ml_utils.precision_recall([0, 0], [1, 0]) == (0.0, 0.0)


def test_f1():
    assert ml_utils.f1(0.8, 0.6) == pytest.approx(0.686, abs=1e-3)
    assert ml_utils.f1(0.0, 0.0) == 0.0
    assert ml_utils.f1(0.8, 0.0) == 0.0


def test_split_and_scale():
    X = [[float(i), float(i * 10)] for i in range(20)]
    y = [0] * 10 + [1] * 10
    X_tr, X_te, y_tr, y_te, scaler = ml_utils.split_and_scale(X, y, test_size=0.25, seed=42)
    assert len(X_tr) == 15
    assert len(X_te) == 5
    assert X_tr.mean(axis=0) == pytest.approx([0.0, 0.0], abs=1e-9)
    assert not (X_te.mean(axis=0) == pytest.approx([0.0, 0.0], abs=1e-9))
