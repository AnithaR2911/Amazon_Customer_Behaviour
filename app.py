import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from flask import Flask, request, jsonify
import joblib
from waitress import serve
import os

app = Flask(__name__)

MODEL_FILE = 'clv_linear_model.pkl'
FEATURES_FILE = 'model_features.pkl'

# Train and save model only if not already saved
if not (os.path.exists(MODEL_FILE) and os.path.exists(FEATURES_FILE)):
    # Prepare the dataset
    # NOTE: In a stateless deployment, provide data or ship pre-trained model files.
    raise RuntimeError('Model files not found. Provide clv_linear_model.pkl and model_features.pkl.')

# API endpoint for prediction
@app.route('/predict', methods=['POST'])
def predict():
    model = joblib.load(MODEL_FILE)
    feature_names = joblib.load(FEATURES_FILE)
    data = request.get_json()
    if isinstance(data, list):
        input_df = pd.DataFrame(data)
    else:
        input_df = pd.DataFrame([data])
    input_df = pd.get_dummies(input_df)
    input_df = input_df.reindex(columns=feature_names, fill_value=0)
    preds = model.predict(input_df)
    if len(preds) == 1:
        return jsonify({'predicted_CLV': float(preds[0])})
    return jsonify({'predicted_CLV': [float(x) for x in preds]})

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})

if __name__ == '__main__':
    serve(app, host='0.0.0.0', port=8080)
