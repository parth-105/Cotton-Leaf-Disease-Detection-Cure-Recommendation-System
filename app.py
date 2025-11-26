from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import json
import base64
from pathlib import Path

app = Flask(__name__)

# Load labels configuration
LABELS_JSON_PATH = Path('labels.json')
with open(LABELS_JSON_PATH, 'r') as f:
    label_manifest = json.load(f)

HEALTHY_CLASS_NAME = label_manifest['healthy_label']
DISEASE_CLASS_NAMES = label_manifest['disease_labels']
disease_index_to_name = {idx: name for idx, name in enumerate(DISEASE_CLASS_NAMES)}

# Load disease cure information
CURES_JSON_PATH = Path('disease_cures.json')
try:
    with open(CURES_JSON_PATH, 'r', encoding='utf-8') as f:
        disease_cures = json.load(f)
    print("[OK] Disease cure information loaded")
except Exception as e:
    print(f"[WARNING] Could not load disease cures: {e}")
    disease_cures = {}

# Model paths
BINARY_MODEL_PATH = Path('B_best.h5')
MULTICLASS_MODEL_PATH = Path('M_best.h5')

# Load models
print("Loading models...")
try:
    binary_model = tf.keras.models.load_model(str(BINARY_MODEL_PATH))
    print(f"[OK] Binary model loaded from {BINARY_MODEL_PATH}")
except Exception as e:
    print(f"[ERROR] Error loading binary model: {e}")
    binary_model = None

try:
    multiclass_model = tf.keras.models.load_model(str(MULTICLASS_MODEL_PATH))
    print(f"[OK] Multiclass model loaded from {MULTICLASS_MODEL_PATH}")
except Exception as e:
    print(f"[ERROR] Error loading multiclass model: {e}")
    multiclass_model = None

if binary_model is None or multiclass_model is None:
    raise RuntimeError("Failed to load models. Please check model files exist.")

print("[OK] All models loaded successfully!")

# Configuration
IMG_SIZE = (224, 224)
HEALTHY_THRESHOLD = 0.6

def preprocess_image(image_bytes):
    """Preprocess image for EfficientNet inference"""
    try:
        # Load and convert image
        image = Image.open(io.BytesIO(image_bytes))
        image = image.convert('RGB')
        
        # Resize to model input size
        image = image.resize(IMG_SIZE, Image.BILINEAR)
        
        # Convert to numpy array
        image_array = np.array(image, dtype=np.float32)
        
        # Apply EfficientNet preprocessing
        image_array = tf.keras.applications.efficientnet.preprocess_input(image_array)
        
        # Add batch dimension
        return np.expand_dims(image_array, axis=0)
    except Exception as e:
        raise ValueError(f"Image preprocessing failed: {str(e)}")

def predict_leaf(image_bytes):
    """Two-stage prediction pipeline"""
    if binary_model is None or multiclass_model is None:
        raise RuntimeError("Models not loaded")
    
    # Preprocess image
    tensor = preprocess_image(image_bytes)
    
    # Stage 1: Binary classification (Healthy vs Diseased)
    binary_pred = binary_model.predict(tensor, verbose=0)
    diseased_prob = float(binary_pred.ravel()[0])
    healthy_prob = float(1.0 - diseased_prob)
    is_healthy = healthy_prob >= HEALTHY_THRESHOLD
    
    result = {
        'stage1_prob_healthy': healthy_prob,
        'stage1_prob_diseased': diseased_prob,
        'healthy_threshold': HEALTHY_THRESHOLD,
        'is_healthy': bool(is_healthy),
        'disease_label': None,
        'disease_confidence': 0.0,
        'disease_probs': {}
    }
    
    # Stage 2: Disease classification (only if diseased)
    if not is_healthy:
        disease_probs = multiclass_model.predict(tensor, verbose=0).ravel()
        top_idx = int(np.argmax(disease_probs))
        predicted_disease = disease_index_to_name[top_idx]
        result['disease_label'] = predicted_disease
        result['disease_confidence'] = float(disease_probs[top_idx])
        
        # Get all disease probabilities
        result['disease_probs'] = {
            disease_index_to_name[idx]: float(prob) 
            for idx, prob in enumerate(disease_probs)
        }
        
        # Get cure information for the predicted disease
        if predicted_disease in disease_cures:
            result['cure_info'] = disease_cures[predicted_disease]
        else:
            result['cure_info'] = None
    else:
        result['disease_confidence'] = float(diseased_prob)
        result['cure_info'] = None
    
    return result

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint for image prediction - Stage 1 only (Healthy/Diseased)"""
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    # Validate file type
    if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp', '.webp')):
        return jsonify({'error': 'Invalid file type. Please upload an image file.'}), 400
    
    try:
        image_bytes = file.read()
        
        # Validate image can be opened
        try:
            Image.open(io.BytesIO(image_bytes)).verify()
        except Exception:
            return jsonify({'error': 'Invalid image file. Please upload a valid image.'}), 400
        
        # Reset file pointer
        file.seek(0)
        image_bytes = file.read()
        
        # Convert image to base64 for frontend display
        image_base64 = base64.b64encode(image_bytes).decode('utf-8')
        image_data_url = f"data:image/{file.filename.split('.')[-1]};base64,{image_base64}"
        
        # Stage 1: Binary classification only
        tensor = preprocess_image(image_bytes)
        binary_pred = binary_model.predict(tensor, verbose=0)
        diseased_prob = float(binary_pred.ravel()[0])
        healthy_prob = float(1.0 - diseased_prob)
        is_healthy = healthy_prob >= HEALTHY_THRESHOLD
        
        result = {
            'stage1_prob_healthy': healthy_prob,
            'stage1_prob_diseased': diseased_prob,
            'healthy_threshold': HEALTHY_THRESHOLD,
            'is_healthy': bool(is_healthy),
            'image_data_url': image_data_url
        }
        
        return jsonify(result)
        
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/predict_disease', methods=['POST'])
def predict_disease():
    """API endpoint for disease identification - Stage 2"""
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    try:
        image_bytes = file.read()
        
        # Convert image to base64 for frontend display
        image_base64 = base64.b64encode(image_bytes).decode('utf-8')
        image_data_url = f"data:image/{file.filename.split('.')[-1]};base64,{image_base64}"
        
        # Stage 2: Disease classification
        tensor = preprocess_image(image_bytes)
        disease_probs = multiclass_model.predict(tensor, verbose=0).ravel()
        top_idx = int(np.argmax(disease_probs))
        predicted_disease = disease_index_to_name[top_idx]
        
        result = {
            'disease_label': predicted_disease,
            'disease_confidence': float(disease_probs[top_idx]),
            'disease_probs': {
                disease_index_to_name[idx]: float(prob) 
                for idx, prob in enumerate(disease_probs)
            },
            'image_data_url': image_data_url
        }
        
        # Get cure information
        if predicted_disease in disease_cures:
            result['cure_info'] = disease_cures[predicted_disease]
        else:
            result['cure_info'] = None
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'binary_model_loaded': binary_model is not None,
        'multiclass_model_loaded': multiclass_model is not None,
        'disease_classes': len(DISEASE_CLASS_NAMES)
    })

if __name__ == '__main__':
    print("\n" + "="*50)
    print("Cotton Leaf Disease Detector - Flask App")
    print("="*50)
    print(f"Healthy class: {HEALTHY_CLASS_NAME}")
    print(f"Disease classes: {', '.join(DISEASE_CLASS_NAMES)}")
    print(f"Healthy threshold: {HEALTHY_THRESHOLD}")
    print("="*50)
    print("\nStarting Flask server...")
    print("Open http://localhost:5000 in your browser\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)

