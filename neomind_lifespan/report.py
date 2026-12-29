"""Generate an experimental model-comparison PDF report.

This module does not estimate a person's date or year of death. It only reports
outputs from supplied, pre-trained regression models and clearly labels them
as non-clinical estimates.
"""
from __future__ import annotations

import html
import json
import math
import os
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Mapping

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


DEFAULT_STACK_MODEL = Path("models/stacking_lifespan.pkl")
DEFAULT_BAGGING_MODEL = Path("models/bagging_rf_lifespan.pkl")


class LifespanReportError(RuntimeError):
    """Raised when model inference or report generation cannot complete."""


def load_input(path: str | Path) -> dict[str, Any]:
    """Load one feature record from a JSON object."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LifespanReportError(f"Cannot read input JSON: {exc}") from exc
    if not isinstance(payload, dict) or not payload:
        raise LifespanReportError("Input JSON must be a non-empty object of model features.")
    return payload


def _model_features(model: Any, record: Mapping[str, Any]) -> pd.DataFrame:
    """Align input columns to the estimator's recorded training schema."""
    expected = getattr(model, "feature_names_in_", None)
    if expected is None:
        # Estimators without feature_names_in_ must receive the caller's keys
        # in their supplied order; no undocumented feature mapping is guessed.
        frame = pd.DataFrame([dict(record)])
    else:
        columns = list(expected)
        missing = [name for name in columns if name not in record]
        if missing:
            raise LifespanReportError(
                "Input is missing model training features: " + ", ".join(missing)
            )
        frame = pd.DataFrame([{name: record[name] for name in columns}], columns=columns)
    for name, value in frame.iloc[0].items():
        if isinstance(value, (int, float)) and not math.isfinite(float(value)):
            raise LifespanReportError(f"Feature {name!r} must be finite.")
    return frame


def predict_models(
    record: Mapping[str, Any],
    stacking_path: str | Path = DEFAULT_STACK_MODEL,
    bagging_path: str | Path = DEFAULT_BAGGING_MODEL,
) -> dict[str, float]:
    """Load both trusted local estimators and return finite regression outputs."""
    predictions: dict[str, float] = {}
    for label, path in (("stacking", stacking_path), ("bagging", bagging_path)):
        model_path = Path(path)
        if not model_path.is_file():
            raise LifespanReportError(f"Model file not found: {model_path}")
        try:
            estimator = joblib.load(model_path)
            features = _model_features(estimator, record)
            raw = estimator.predict(features)
            value = float(raw[0])
        except LifespanReportError:
            raise
        except Exception as exc:
            raise LifespanReportError(f"{label} model prediction failed: {exc}") from exc
        if not math.isfinite(value):
            raise LifespanReportError(f"{label} model returned a non-finite prediction.")
        predictions[label] = value
    return predictions


def _responses_api_explanation(predictions: Mapping[str, float]) -> str:
    """Optionally request a cautious narrative using the OpenAI Responses API."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return (
            "Narrative generation was not requested because OPENAI_API_KEY is not set. "
            "The numeric outputs below are experimental model estimates, not a clinical "
            "assessment or a reliable prediction of an individual's lifespan."
        )
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.getenv("OPENAI_MODEL", "gpt-5-mini")
    prompt = (
        "Explain these experimental machine-learning regression outputs in plain language: "
        f"stacking={predictions['stacking']:.2f}, bagging={predictions['bagging']:.2f}. "
        "Do not present them as a diagnosis, validated life expectancy, or a date/year of death. "
        "Do not invent patient facts, causes, probabilities, or treatment recommendations. "
        "State that validity depends on representative training data and external validation."
    )
    body = json.dumps({
        "model": model,
        "input": [{"role": "user", "content": [{"type": "input_text", "text": prompt}]}],
        "max_output_tokens": 350,
    }).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url}/responses",
        data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=float(os.getenv("GPT_TIMEOUT_SECONDS", "45"))) as response:
            data = json.loads(response.read().decode("utf-8"))
        if data.get("output_text"):
            return str(data["output_text"]).strip()
        chunks = []
        for item in data.get("output", []):
            for content in item.get("content", []):
                if content.get("type") == "output_text" and content.get("text"):
                    chunks.append(content["text"])
        return "\n".join(chunks).strip() or "The language model returned no explanatory text."
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
        return f"Optional narrative unavailable ({type(exc).__name__}). Numeric model outputs are shown without interpretation."


def _make_chart(predictions: Mapping[str, float], destination: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    labels = ["Stacking ensemble", "Bagging ensemble"]
    values = [predictions["stacking"], predictions["bagging"]]
    bars = ax.bar(labels, values)
    ax.set_ylabel("Model output (target units)")
    ax.set_title("Comparison of experimental model outputs")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.2f}",
                ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def generate_pdf_report(
    record: Mapping[str, Any],
    predictions: Mapping[str, float],
    output_path: str | Path = "reports/lifespan_model_report.pdf",
    narrative: str | None = None,
) -> Path:
    """Write a PDF containing model outputs, a comparison chart and limitations."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    narrative = narrative or _responses_api_explanation(predictions)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ReportTitle", parent=styles["Title"], alignment=TA_CENTER))
    styles.add(ParagraphStyle(name="SmallNote", parent=styles["BodyText"], fontSize=8, leading=11))
    safe_narrative = html.escape(narrative).replace("\n", "<br/>")

    with tempfile.TemporaryDirectory(prefix="neomind-report-") as temp_dir:
        chart_path = Path(temp_dir) / "model_comparison.png"
        _make_chart(predictions, chart_path)
        story = [
            Paragraph("NeoMind — Experimental Model Report", styles["ReportTitle"]),
            Spacer(1, 5 * mm),
            Paragraph(
                "This document reports outputs from two supplied regression estimators. "
                "It is not a medical record, diagnosis, clinical decision, or validated life-expectancy assessment.",
                styles["SmallNote"],
            ),
            Spacer(1, 6 * mm),
            Paragraph("Model outputs", styles["Heading2"]),
            Table(
                [["Estimator", "Output (target units)"],
                 ["Stacking ensemble", f"{predictions['stacking']:.2f}"],
                 ["Bagging ensemble", f"{predictions['bagging']:.2f}"]],
                style=TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#26364a")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                    ("PADDING", (0, 0), (-1, -1), 7),
                ]),
                colWidths=[90 * mm, 65 * mm],
            ),
            Spacer(1, 6 * mm),
            Image(str(chart_path), width=165 * mm, height=78 * mm),
            Spacer(1, 4 * mm),
            Paragraph("AI-generated explanation", styles["Heading2"]),
            Paragraph(safe_narrative, styles["BodyText"]),
            Spacer(1, 6 * mm),
            Paragraph("Input feature names", styles["Heading2"]),
            Paragraph(html.escape(", ".join(map(str, record.keys()))), styles["SmallNote"]),
            Spacer(1, 6 * mm),
            Paragraph("Important limitations", styles["Heading2"]),
            Paragraph(
                "The model outputs must not be interpreted as a person's expected age at death, "
                "year of death, or remaining lifespan unless the model was specifically trained "
                "and independently validated for a clearly defined survival-analysis target. "
                "A regression model trained on a column called 'lifespan' does not establish "
                "clinical validity. Do not use this report to make healthcare, insurance, "
                "employment, or other consequential decisions. Use appropriately governed, "
                "representative data and qualified clinical review.",
                styles["SmallNote"],
            ),
        ]
        SimpleDocTemplate(str(output), pagesize=A4, title="NeoMind Experimental Model Report",
                          rightMargin=18 * mm, leftMargin=18 * mm,
                          topMargin=16 * mm, bottomMargin=16 * mm).build(story)
    return output
