# from flask import Flask, request, jsonify, render_template
# from werkzeug.utils import secure_filename
# import os

# app = Flask(__name__)

# # Configuration
# UPLOAD_FOLDER = 'uploads'
# ALLOWED_EXTENSIONS = {'wav', 'mp3', 'ogg', 'flac', 'm4a'}
# os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
# app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB file size limit

# def allowed_file(filename):
#     """Check if the uploaded file has an allowed extension."""
#     return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# @app.route('/')
# def index():
#     """Serve the frontend page."""
#     return render_template('index.html')

# @app.route('/upload', methods=['POST'])
# def upload_file():
#     """Handle file uploads and process them."""
#     if 'file' not in request.files:
#         return jsonify({'error': 'No file part'}), 400
    
#     file = request.files['file']

#     if file.filename == '':
#         return jsonify({'error': 'No selected file'}), 400

#     if file and allowed_file(file.filename):
#         filename = secure_filename(file.filename)
#         file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
#         file.save(file_path)

#         # Placeholder: Replace with real baby cry analysis logic
#         analysis_result = analyze_audio(file_path)

#         return jsonify({'message': 'File uploaded successfully', 'analysis': analysis_result})
#     else:
#         return jsonify({'error': 'Invalid file format'}), 400

# def analyze_audio(file_path):
#     """
#     Placeholder function to analyze baby cry audio.
#     Replace this with actual machine learning/audio processing logic.
#     """
#     return "Analysis result: The baby is crying due to waw"

# if __name__ == '__main__':
#     app.run(debug=True)







































from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
import os
import xgboost as xgb
import numpy as np
import librosa  # For audio feature extraction
import json

app = Flask(__name__)

# Base directory for absolute paths (handles spaces like 'baby cry')
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Configuration
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
ALLOWED_EXTENSIONS = {'wav', 'mp3', 'ogg', 'flac', 'm4a'}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB file size limit

# Load XGBoost Model
try:
    model = xgb.XGBClassifier()
    model_path = os.path.join(BASE_DIR, 'templates', 'model.json')
    model.load_model(model_path)
    print(f"✅ Model loaded successfully from: {model_path}")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None

# Define function to check allowed file formats
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/favicon.ico')
def favicon():
    """Handle favicon requests to prevent 404 errors."""
    return '', 204  # No Content response

@app.route('/upload', methods=['POST'])
def upload_file():
    # Check if model is loaded
    if model is None:
        return jsonify({'error': 'Model not loaded. Please restart the server.'}), 503
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        print(f"📥 Saving upload to: {file_path}")
        file.save(file_path)

        try:
            # Extract features from the audio file
            features = extract_features(file_path)
            
            if features is None:
                return jsonify({'error': 'Failed to extract features from audio file', 'detail': 'No features returned'}), 500

            # Perform prediction
            prediction = make_prediction(features)

            return jsonify({'message': 'File uploaded successfully', 'analysis': prediction})
        
        except Exception as e:
            print(f"❌ Error during analysis: {e}")
            import traceback
            traceback.print_exc()
            return jsonify({'error': f'Analysis failed: {str(e)}'}), 500
    
    return jsonify({'error': 'Invalid file format'}), 400

import librosa
import numpy as np

# Feature extraction parameters
n_mfcc = 40
n_fft = 1024  # FFT size
hop_length = int(0.010 * 16000)  # 10 ms @ 16 kHz -> 160
win_length = int(0.025 * 16000)  # 25 ms @ 16 kHz -> 400
window = 'hann'
n_chroma = 12
n_mels = 128
n_bands = 7  # spectral contrast bands (returns n_bands + 1 features)
fmin = 100

def extract_features(file_path):
    """Extract features from a single audio file."""
    try:
        # Load the audio file (mono, 16 kHz)
        print(f"🎧 Loading audio for feature extraction: {file_path}")
        y, sr = librosa.load(file_path, sr=16000, mono=True)

        # Short-time Fourier transform magnitude
        S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length, win_length=win_length, window=window))

        # Extract features
        mfcc = np.mean(
            librosa.feature.mfcc(
                y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length, win_length=win_length, window=window
            ).T,
            axis=0,
        )
        mel = np.mean(
            librosa.feature.melspectrogram(
                y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, win_length=win_length, window=window, n_mels=n_mels
            ).T,
            axis=0,
        )
        chroma = np.mean(
            librosa.feature.chroma_stft(S=S, sr=sr, n_chroma=n_chroma).T,
            axis=0,
        )
        contrast = np.mean(
            librosa.feature.spectral_contrast(S=S, sr=sr, n_bands=n_bands, fmin=fmin).T,
            axis=0,
        )
        tonnetz = np.mean(librosa.feature.tonnetz(y=y, sr=sr).T, axis=0)

        # Concatenate all features into a single array
        features = np.concatenate((mfcc, chroma, mel, contrast, tonnetz))
        print(f"✅ File processed - extracted {features.shape[0]} features")
        
        # Reshape for model input compatibility
        features = features.reshape(1, -1)  # e.g., (194,) -> (1, 194)

        return features

    except Exception as e:
        print(f"❌ Error in feature extraction: {e}")
        import traceback
        traceback.print_exc()
        # Re-raise so the caller can return an informative JSON error
        raise

def make_prediction(features):
    """Use the XGBoost model to make a prediction based on extracted features."""
    try:
        print("🔮 Model is predicting...")
        print(f"Input features shape: {features.shape}")
        
        # Check if model has n_features_in_ attribute (only available after training/loading)
        if hasattr(model, 'n_features_in_'):
            print(f"Model expects {model.n_features_in_} features")
        
        # Make prediction
        prediction = model.predict(features)
        
        # Example categories (Modify based on your dataset)
        categories = ["Belly Pain", "Burping", "Discomfort", "Hunger", "Tiredness"]
        print(f"Prediction result: {prediction[0]}")
        
        predicted_category = categories[int(prediction[0])]
        print(f"✅ Predicted category: {predicted_category}")
        
        return f"The baby is crying due to {predicted_category}"
    
    except Exception as e:
        print(f"❌ Error in prediction: {e}")
        import traceback
        traceback.print_exc()
        raise

if __name__ == '__main__':
    app.run(debug=True)
