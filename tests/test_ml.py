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


def test_clean_customers_preserves_input_and_drops_invalid():
    raw = prep.load_raw("data/customers.csv")
    orig = raw.copy()
    clean = prep.clean_customers(raw)
    assert raw.equals(orig)
    assert clean["avg_speed_mbps"].isna().sum() == 31
    assert set(clean["churned"].unique()) == {0, 1}


def test_churn_rate_by_sorted(customers):
    rates = prep.churn_rate_by(customers, "payment_mode")
    assert list(rates.index) == sorted(rates.index)
    assert rates["AutoPay"] == 15.9


def test_split_data_stratified_counts(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    assert len(X_train) == 450
    assert len(X_test) == 150
    assert int(y_test.sum()) == 40


def test_group_report_zero_actual_churners():
    report = train.group_report([1, 0, 0, 1, 1], [1, 1, 0, 0, 1], ["B", "A", "A", "B", "B"])
    assert list(report.index) == ["A", "B"]
    assert report.loc["A", "recall"] == 0.0
    assert report.loc["B", "recall"] == 0.667


def test_tickets_predict_confidence_fallback():
    df = pd.read_csv("data/tickets.csv")
    model = tickets.build_text_model().fit(df["text"], df["category"])
    cat, prob = tickets.predict_ticket(model, "Net not working since morning")
    assert cat == "no_connection"
    assert prob >= 0.5
    low_cat, _ = tickets.predict_ticket(model, "hello")
    assert low_cat == "needs_human"


def test_tickets_top_words():
    df = pd.read_csv("data/tickets.csv")
    model = tickets.build_text_model().fit(df["text"], df["category"])
    words = tickets.top_words(model, "billing", n=5)
    assert len(words) == 5
    assert "bill" in words


def test_tickets_cli_no_args(capsys):
    rc = tickets.main([])
    captured = capsys.readouterr()
    assert rc == 1
    assert "Usage: python tickets.py" in captured.err
