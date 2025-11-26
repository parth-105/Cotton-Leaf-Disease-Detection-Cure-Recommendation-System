# Cotton Leaf Disease Detector - Flask Web Application

A two-stage AI-powered web application for detecting and classifying cotton leaf diseases using deep learning.

## Features

- **Stage 1**: Binary classification - Determines if a leaf is Healthy or Diseased
- **Stage 2**: Disease classification - If diseased, identifies the specific disease type
- **6 Disease Classes**: 
  - Bacterial Blight
  - Curl Virus
  - Herbicide Growth Damage
  - Leaf Hopper Jassids
  - Leaf Redding
  - Leaf Variegation

## Requirements

- Python 3.8 or higher
- TensorFlow 2.15.0
- Flask 3.0.0
- Pillow 10.1.0
- NumPy 1.24.3

## Installation

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Ensure model files are in the project root:**
   - `B_best.h5` (Binary model)
   - `M_best.h5` (Multiclass model)
   - `labels.json` (Label configuration)

## Running the Application

1. **Start the Flask server:**
   ```bash
   python app.py
   ```

2. **Open your browser and navigate to:**
   ```
   http://localhost:5000
   ```

3. **Upload a cotton leaf image** and get instant predictions!

## Project Structure

```
cotton-leaf-flask/
├── app.py                 # Flask application
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── B_best.h5            # Binary classification model
├── M_best.h5            # Multiclass disease model
├── labels.json          # Label configuration
└── templates/
    └── index.html       # Web interface
```

## API Endpoints

### POST /predict
Upload an image and get disease prediction.

**Request:**
- Method: POST
- Content-Type: multipart/form-data
- Body: image file

**Response:**
```json
{
  "stage1_prob_healthy": 0.95,
  "stage1_prob_diseased": 0.05,
  "is_healthy": true,
  "disease_label": null,
  "disease_confidence": 0.0,
  "disease_probs": {}
}
```

### GET /health
Check application health and model status.

## Usage

1. Click or drag & drop an image of a cotton leaf
2. Click "Analyze Leaf" button
3. View Stage 1 results (Healthy/Diseased)
4. If diseased, view Stage 2 results (specific disease type with probabilities)

## Notes

- Supported image formats: JPG, PNG, JPEG, GIF, BMP, WEBP
- Images are automatically resized to 224x224 pixels
- Healthy threshold: 0.6 (60% confidence)
- Models use EfficientNetB0 architecture

## Troubleshooting

- **Models not loading**: Ensure `B_best.h5` and `M_best.h5` are in the project root
- **Labels error**: Ensure `labels.json` exists in the project root
- **Port already in use**: Change port in `app.py` (line: `app.run(..., port=5000)`)

## License

This project is for educational purposes.

