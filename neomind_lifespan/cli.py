"""Command-line entry point for NeoMind's experimental lifespan report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .report import LifespanReportError, generate_pdf_report, load_input, predict_models


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate an experimental model-comparison PDF.")
    parser.add_argument("--input", required=True, help="JSON file containing one model feature record.")
    parser.add_argument("--stacking-model", default="models/stacking_lifespan.pkl")
    parser.add_argument("--bagging-model", default="models/bagging_rf_lifespan.pkl")
    parser.add_argument("--output", default="reports/lifespan_model_report.pdf")
    args = parser.parse_args()
    try:
        record = load_input(args.input)
        predictions = predict_models(record, args.stacking_model, args.bagging_model)
        path = generate_pdf_report(record, predictions, args.output)
        print(json.dumps({"status": "ok", "report": str(path), "predictions": predictions}, indent=2))
        return 0
    except LifespanReportError as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
