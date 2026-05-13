from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np

app = Flask(__name__)

# Enable CORS
CORS(app)

# Load model
model = joblib.load('model.pkl')

@app.route('/')
def home():
    return jsonify({
        "message": "Healthcare Prediction API Running"
    })

@app.route('/predict', methods=['POST'])
def predict():

    try:

        data = request.get_json()

        # Prepare features
        features = np.array([
            data['age'],
            data['glucose'],
            data['blood_pressure'],
            data['previous_admissions'],
            data['cholesterol']
        ]).reshape(1, -1)

        # Prediction
        prediction = model.predict(features)[0]

        # Probability
        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(features)[0][1]
        else:
            probability = 0.0

        # Return response
        return jsonify({
            "prediction": int(prediction),
            "probability": round(float(probability), 2),
            "status": "success"
        })

    except Exception as e:

        return jsonify({
            "status": "error",
            "message": str(e)
        })

if __name__ == '__main__':
    app.run(debug=True)