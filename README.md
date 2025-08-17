# CLV Prediction API

Predict Customer Lifetime Value (CLV) via a Linear Regression model.
This repo includes a ready-to-serve Flask API (served by Waitress) and pre-trained model files.

## Files
- `app.py` — API with `/predict` and `/health` endpoints
- `requirements.txt` — dependencies
- `clv_linear_model.pkl` — trained model
- `model_features.pkl` — one-hot feature list used at training time

## Local Run
```bash
pip install -r requirements.txt
python app.py
```
The server listens on port 8080 by default.

## Render Deployment
- Build Command: `pip install -r requirements.txt`
- Start Command: `python app.py`

## Request Examples
Single JSON:
```bash
curl -X POST https://<your-service>/predict   -H "Content-Type: application/json"   -d '{"Age": 35, "Purchase_Amount": 200, "Discount_Applied_Yes": 1, "Payment_Method_Credit Card": 1, "Payment_Method_Cash": 0, "Payment_Method_Paypal": 0, "Loyalty_Score": 75}'
```

Batch JSON (list):
```bash
curl -X POST https://<your-service>/predict   -H "Content-Type: application/json"   -d '[{"Age": 35, "Purchase_Amount": 200, "Discount_Applied_Yes": 1, "Payment_Method_Credit Card": 1, "Payment_Method_Cash": 0, "Payment_Method_Paypal": 0, "Loyalty_Score": 75}]'
```

## Notes
- Incoming JSON is one-hot aligned to `model_features.pkl`. Missing dummies are filled with 0.
- Retraining is **not** done at runtime on Render; models are shipped as `.pkl` files.
- Current model (trained here) metrics:
  - R^2: 0.6955
  - MSE: 827296.24
