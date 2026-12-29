import json

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from neomind_lifespan.report import (
    LifespanReportError,
    generate_pdf_report,
    load_input,
    predict_models,
)


def test_load_input_requires_non_empty_json_object(tmp_path):
    path = tmp_path / "input.json"
    path.write_text(json.dumps([]), encoding="utf-8")
    with pytest.raises(LifespanReportError):
        load_input(path)


def test_predict_models_aligns_training_feature_order(tmp_path):
    X = pd.DataFrame({"age": [20, 30, 40], "bmi": [20.0, 25.0, 30.0]})
    y = np.array([70.0, 75.0, 80.0])
    model = DummyRegressor(strategy="mean").fit(X, y)
    stack_path, bag_path = tmp_path / "stack.pkl", tmp_path / "bag.pkl"
    import joblib
    joblib.dump(model, stack_path)
    joblib.dump(model, bag_path)

    result = predict_models({"bmi": 24.0, "age": 35}, stack_path, bag_path)
    assert result == {"stacking": 75.0, "bagging": 75.0}


def test_predict_models_rejects_missing_features(tmp_path):
    X = pd.DataFrame({"age": [20, 30, 40], "bmi": [20.0, 25.0, 30.0]})
    model = DummyRegressor().fit(X, [70, 75, 80])
    path = tmp_path / "model.pkl"
    import joblib
    joblib.dump(model, path)
    with pytest.raises(LifespanReportError, match="missing model training features"):
        predict_models({"age": 35}, path, path)


def test_generate_pdf_report_includes_report_file(tmp_path):
    output = tmp_path / "report.pdf"
    result = generate_pdf_report(
        {"age": 35, "bmi": 24},
        {"stacking": 75.0, "bagging": 74.5},
        output,
        narrative="Experimental outputs only.",
    )
    assert result.is_file()
    assert result.stat().st_size > 1000
