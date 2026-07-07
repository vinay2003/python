from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load the trained model
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'best_model.pkl')
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return render_template('result.html', prediction_text="Model not loaded. Please train the model first.", risk_level="danger")
    
    try:
        # Get values from the form
        annual_rainfall = float(request.form['annual_rainfall'])
        cloud_visibility = float(request.form['cloud_visibility'])
        seasonal_rainfall = float(request.form['seasonal_rainfall'])
        humidity = float(request.form['humidity'])
        
        # Create a feature array
        features = np.array([[annual_rainfall, cloud_visibility, seasonal_rainfall, humidity]])
        
        # Predict using the loaded model
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0][1] if hasattr(model, 'predict_proba') else None
        
        # Determine the result and styling
        if prediction == 1:
            risk_level = "danger"
            prediction_text = "High Risk of Flooding"
            message = "A high probability of flooding has been detected. Authorities should issue evacuation advisories immediately."
        else:
            risk_level = "success"
            prediction_text = "Low Risk of Flooding"
            message = "The probability of flooding is low based on the current meteorological readings."
            
        prob_text = f"Confidence: {probability * 100:.2f}%" if probability is not None else ""
            
        return render_template('result.html', 
                               prediction_text=prediction_text, 
                               risk_level=risk_level, 
                               message=message,
                               prob_text=prob_text,
                               annual_rainfall=annual_rainfall,
                               cloud_visibility=cloud_visibility,
                               seasonal_rainfall=seasonal_rainfall,
                               humidity=humidity)
                               
    except Exception as e:
        return render_template('result.html', prediction_text=f"Error occurred: {str(e)}", risk_level="danger")

if __name__ == "__main__":
    # Get port from environment variable or default to 5000
    port = int(os.environ.get("PORT", 5000))
    # Run the app
    app.run(host='0.0.0.0', port=port, debug=True)
