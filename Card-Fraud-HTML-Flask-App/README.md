# CardGuard — Card Fraud Detection Web App

A friendly Flask HTML interface for the Milestone 2 card-fraud model. It uses the same preprocessing and PyTorch architectures defined in `Card_Fraud_Milestone_2.ipynb`.

## 1. Export the model from Colab
Run all notebook cells, including the final artefact-saving cell. Download the `artifacts` directory and copy these three files into this project's `artifacts/` directory:

- `scaler.joblib`
- `model_config.json`
- `baseline_neural_network.pt`
- `main_deep_neural_network.pt`

The app reads the selected model and the corresponding validation threshold from `model_config.json`. Do not retrain a scaler in the Flask application.

## 2. Install (Windows PowerShell)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Run the HTML website
```powershell
python app.py
```
Open this address in Chrome or Edge:

`http://127.0.0.1:5000`

The page includes an example JSON format button. The example values are illustrative input values only, not a real transaction or a verified prediction.

## Input format
The app requires exactly these raw transaction fields:
- `Time`
- `Amount`
- `V1` through `V28`

The inference code derives `log_amount`, `hour_sin`, and `hour_cos`, then applies the scaler exported from the notebook.

## Notes
- CPU inference is used.
- Invalid or incomplete JSON is shown as a message on the page.
- This is an academic prototype, not a production fraud detection service.
- Do not upload the original credit-card dataset to a public GitHub repository.
