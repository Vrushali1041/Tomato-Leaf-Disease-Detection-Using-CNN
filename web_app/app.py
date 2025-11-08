from flask import Flask, render_template, request
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from disease_solutions import disease_solutions


# Flask App Configuration
# ------------------------------
# app = Flask(__name__)
app = Flask(__name__,        
            template_folder=os.path.join(os.path.dirname(__file__), 'templates'),
            static_folder=os.path.join(os.path.dirname(__file__), 'static'))

# UPLOAD_FOLDER = 'static/uploads/'

UPLOAD_FOLDER = os.path.join(app.static_folder, 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load the Trained CNN Model
# ------------------------------
# MODEL_PATH = "../models/tomato_model_full.keras"
# model = load_model(MODEL_PATH)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, '..', 'models', 'tomato_model_full.keras')
MODEL_PATH = os.path.abspath(MODEL_PATH)

print("Model path:", MODEL_PATH)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f" Model not found at: {MODEL_PATH}. Please check the path.")


model = load_model(MODEL_PATH)
print("Model loaded successfully!")
TARGET_SIZE = (224, 224)  

def allowed_file(filename):
    """Allow only PNG, JPG, and JPEG images."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Prediction Function
# ------------------------------
def predict_disease(img_path):
    """
    Load an image, preprocess it, predict disease, and return class name.
    """
    img = image.load_img(img_path, target_size=TARGET_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0  # Normalize the image

    pred_probs = model.predict(img_array)
    pred_class_index = np.argmax(pred_probs, axis=1)[0]

    # Class mapping
    index_to_class = {
      0: 'Tomato_Bacterial_spot',
      1: 'Tomato_Early_blight',
      2: 'Tomato_Late_blight',
      3: 'Tomato_Leaf_Mold',
      4: 'Tomato_Septoria_leaf_spot',
      5: 'Tomato_Spider_mites_Two_spotted_spider_mite',
      6: 'Tomato_Target_Spot',
      7: 'Tomato_Tomato_YellowLeaf_Curl_Virus',
      8: 'Tomato_Tomato_mosaic_virus',
      9: 'Tomato_healthy'
    }

    predicted_class = index_to_class[pred_class_index]
    return predicted_class


# Routes
# ------------------------------
@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "No file part in the request."

    file = request.files['file']

    if file.filename == '':
        return "No file selected."

    if file and allowed_file(file.filename):
        filename = file.filename
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # os.makedirs(os.path.dirname(filepath), exist_ok=True)

        # file.save(filepath)
        # print(f"File saved to: {filepath}")

        # Predict disease
        predicted_disease = predict_disease(filepath)

        # Get remedy
        solution = disease_solutions.get(predicted_disease, "No solution available for this disease.")

        return render_template(
            'index.html',
            filename=filename,
            prediction=predicted_disease,
            remedy=solution
        )
    else:
        return "Invalid file type! Please upload only PNG, JPG, or JPEG images."


# ------------------------------
# Run Flask App
# ------------------------------
# if __name__ == '__main__':
#     app.run(debug=True)

if __name__ == '__main__':
    print("Template folder path:", app.template_folder)
    print("Static folder path:", app.static_folder)
    app.run(debug=True)
