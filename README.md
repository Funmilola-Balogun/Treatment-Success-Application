# PTSD Treatment Outcome Predictor & Decision Curve Dashboard

An interactive Streamlit dashboard that demonstrates the regression models and Decision Curve Analysis (DCA) developed for the dissertation *"A Machine Learning Approach for Predicting PTSD Treatment Outcomes in Veterans Using Decision Curve Analysis of Clinical Trial Metadata."*

Users can adjust hypothetical study-arm characteristics (population, trauma type, baseline severity, treatment duration) and instantly see the resulting predicted treatment success probability, predicted symptom change, and the clinical decision utility of using the model at a chosen risk threshold.

## What This App Does

The dashboard is organised into three tabs:

1. **Prediction Results** — enter study-arm characteristics in the sidebar and view:
   - Predicted treatment success probability (logistic regression)
   - Predicted percentage diagnostic change (linear regression)
   - Whether the predicted change meets the ≥50% success criterion
   - Standardised baseline severity (z-score)
   - A gauge visualisation of success probability against the dataset average, with a marker for the user's chosen decision threshold
   - A predictor contribution chart showing each variable's log-odds contribution to the prediction
   - Plain-language clinical interpretation of each predictor, with supporting literature references

2. **Decision Curve Analysis** — plots net benefit across threshold probabilities (0–50%) for three strategies: the prediction model, Treat All, and Treat None. Shades the region where the model outperforms Treat All, marks the user's selected threshold, and reports net benefit and model advantage at key thresholds (10–50%).

3. **Model Explainer** — reference view of the underlying models' reported performance from the dissertation: classification metrics and odds ratios for the logistic regression model, R²/MAE/RMSE for the linear regression model, and calibration statistics (Brier score, calibration slope and intercept), each with a brief interpretive note.

## Important Note on How Predictions Are Generated

This app does **not** load the original dataset or re-run the trained scikit-learn/statsmodels models. Instead, the logistic and linear regression **coefficients from the dissertation's reduced models** (Chapter 4) are hard-coded into the script, and predictions are computed directly from these coefficients using the user's slider inputs. Similarly, the Decision Curve Analysis on the Prediction Results/DCA tabs is a simplified simulation that assumes a fixed recall/precision split (taken from the dissertation's test-set results) rather than recomputing true/false positives from held-out data.

This makes the app a fast, self-contained teaching and demonstration tool, but the outputs are **illustrative approximations of the dissertation findings**, not live predictions from the original validated model pipeline. It should not be used to inform actual clinical decisions.

## Requirements

```
python >= 3.9
streamlit
numpy
pandas
plotly
```

Install with:

```bash
pip install streamlit numpy pandas plotly
```

## Running the App

```bash
streamlit run ptsd_app.py
```

This will open the dashboard in your default browser (typically at `http://localhost:8501`).

## Inputs (Sidebar Controls)

| Control | Description |
|---|---|
| Veteran Participants (%) | Proportion of study arm participants who are veterans |
| Female Participants (%) | Proportion of female participants |
| Trauma Type | Combat-related / Mixed / MST-Other |
| Baseline Symptom Severity | Pre-treatment CAPS/PCL score (converted internally to a z-score) |
| Treatment Duration (weeks) | Total length of the treatment protocol |
| Decision Threshold | The minimum predicted success probability at which the user would recommend treatment, used to annotate the gauge and DCA plot |

## Model Basis

- **Logistic regression** (binary treatment success, ≥50% diagnostic remission): reduced model coefficients from statsmodels, including trauma type, veteran percentage, female percentage, standardised baseline severity, and treatment duration.
- **Linear regression** (continuous percentage diagnostic change): equivalent reduced OLS model coefficients.
- **Reference statistics** embedded in the app (accuracy 0.969, ROC-AUC 0.995, R² 0.914, Brier score 0.0244, etc.) are taken directly from the dissertation's Chapter 4 results on the held-out test set of 99,491 study arms.

## Limitations

- Coefficients and performance metrics are frozen at the values reported in the dissertation; the app will not reflect any retraining or updates to the underlying models unless the hard-coded values are manually updated.
- The DCA shown here is a simplified, single-prediction simulation for illustrative purposes and differs from the full DCA computed across the entire test set in the dissertation (which uses actual true/false positive counts at each threshold).
- `BASELINE_MEAN` and `BASELINE_STD` used to standardise the entered baseline score are approximate values from the original dataset, not recalculated live.
- All predictions describe aggregated study-arm level patterns, not individual patient outcomes, consistent with the scope of the original research.
