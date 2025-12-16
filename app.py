from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np

# Load pickle
with open("random_forest_classification.pkl", "rb") as f:
    saved_objects = pickle.load(f)

model = saved_objects["model"]
scaler = saved_objects["scaler"]

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Extract data from form
    int_features = [float(x) for x in request.form.values()]
    final_features = [np.array(int_features)]
    
    # Make prediction
    prediction = model.predict(final_features)
    output = 'No machine failure' if prediction[0] == 1 else 'Machine failure'

    return render_template('index.html', prediction_text='Prediction: {}'.format(output))

if __name__ == "__main__":
    app.run(debug=True)
