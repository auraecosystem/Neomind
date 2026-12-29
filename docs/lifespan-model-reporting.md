# NeoMind experimental lifespan-model reporting

This integration connects two **pre-trained regression estimators** to an optional
GPT-compatible explanation service and a PDF report with a model-output chart.

## What it does

1. Reads one JSON object containing the exact feature names used when the models
   were trained.
2. Loads trusted local scikit-learn/joblib artifacts.
3. Aligns feature columns using each estimator's \`feature_names_in_\` metadata
   when available; missing required columns cause an explicit error.
4. Runs the stacking and bagging estimators independently.
5. Optionally asks the OpenAI Responses API (or a compatible endpoint) for a
   cautious plain-language explanation.
6. Writes a PDF containing the two numeric outputs, a comparison chart, input
   feature names, and limitations.

It does **not** train models, infer a date/year of death, or establish a clinical
life-expectancy estimate. A generic regression target named \`lifespan\` is not
equivalent to a properly specified survival-analysis outcome. The integration
must only be used for research and engineering evaluation until the model,
target definition, data provenance, calibration, subgroup performance, and
external validation have been reviewed by qualified experts.

## Expected model artifacts

Place the trained artifacts at:

- \`models/stacking_lifespan.pkl\`
- \`models/bagging_rf_lifespan.pkl\`

These must be trusted files created by your own training pipeline. Loading joblib
files can execute code; never load artifacts from untrusted sources.

The model should have been trained with a pandas DataFrame so scikit-learn
records \`feature_names_in_\`. If that metadata is absent, input columns are
passed in the JSON object's order and must exactly match the training schema.

## Input JSON

Create a private JSON file with one record whose keys and value types match the
model's training features. Do not commit real personal or health data.

\`\`\`json
{
  "age": 42,
  "gender": "F",
  "weight": 64,
  "height": 165,
  "blood_pressure": 118,
  "smoker": 0,
  "alcohol": 0,
  "exercise_freq": 3,
  "diabetes": 0,
  "heart_disease": 0,
  "cancer": 0,
  "cholesterol": 180,
  "urban_residence": 1
}
\`\`\`

This is a schema illustration only. It is not a medically meaningful example,
a recommendation, or an endorsed feature set. Replace it with a record matching
your actual training schema.

## Install and run

From the repository root:

\`\`\`bash
python -m pip install -r requirements.txt
python -m neomind_lifespan.cli --input /path/to/private-record.json
\`\`\`

Override model and report paths:

\`\`\`bash
python -m neomind_lifespan.cli \\
  --input /path/to/private-record.json \\
  --stacking-model models/stacking_lifespan.pkl \\
  --bagging-model models/bagging_rf_lifespan.pkl \\
  --output reports/lifespan_model_report.pdf
\`\`\`

## Optional GPT narrative

Set environment variables in the runtime secret manager (do not commit keys):

- \`OPENAI_API_KEY\` — API key
- \`OPENAI_BASE_URL\` — defaults to \`https://api.openai.com/v1\`
- \`OPENAI_MODEL\` — defaults to \`gpt-5-mini\`
- \`GPT_TIMEOUT_SECONDS\` — defaults to \`45\`

Without a key, the PDF is still generated with a static limitations-aware
explanation. If the API call fails, report generation continues without a
fabricated AI response.

## Tests

\`\`\`bash
python -m pip install pytest
pytest -q tests/test_lifespan_report.py
\`\`\`

The test suite uses synthetic estimator fixtures only; it does not claim to
validate any real-world lifespan model.
