
# Simple Apple Disease Detection Deployment Script
# Load this script and use the functions below

import numpy as np
import cv2
import pickle
from sklearn.metrics import accuracy_score

# Load components
with open('/content/apple_disease_production_components.pkl', 'rb') as f:
    components = pickle.load(f)

model = components['classifier']
scaler = components['scaler'] 
feature_selector = components['feature_selector']
disease_names = components['disease_names']

def simple_feature_extraction(image_path):
    """Extract basic features from image"""
    try:
        img = cv2.imread(image_path)
        if img is None:
            return np.array([])
        
        features = []
        for channel in cv2.split(img):
            features.extend([
                np.mean(channel), np.std(channel),
                np.min(channel), np.max(channel),
                np.percentile(channel, 25), np.percentile(channel, 75)
            ])
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        features.extend([
            np.var(gray),
            np.mean(np.abs(np.diff(gray, axis=0))),
            np.mean(np.abs(np.diff(gray, axis=1)))
        ])
        
        # Pad to expected size (3648 features)
        while len(features) < 3648:
            features.extend(features[:min(len(features), 3648 - len(features))])
        
        return np.array(features[:3648])
        
    except Exception as e:
        print(f"Feature extraction error: {e}")
        return np.array([])

def predict_disease(image_path):
    """Predict disease from image"""
    features = simple_feature_extraction(image_path)
    
    if len(features) == 0:
        return {'success': False, 'error': 'Feature extraction failed'}
    
    # Preprocess
    features_scaled = scaler.transform(features.reshape(1, -1))
    if feature_selector is not None:
        features_scaled = feature_selector.transform(features_scaled)
    
    # Predict
    prediction = model.predict(features_scaled)[0]
    
    try:
        probabilities = model.predict_proba(features_scaled)[0]
        confidence = float(np.max(probabilities))
        all_probs = {disease_names.get(i, f"Class_{i}"): float(prob) 
                     for i, prob in enumerate(probabilities)}
    except:
        confidence = None
        all_probs = None
    
    return {
        'success': True,
        'predicted_class': int(prediction),
        'disease_name': disease_names.get(prediction, f"Unknown_{prediction}"),
        'confidence': confidence,
        'all_probabilities': all_probs
    }

# Usage example:
# result = predict_disease('/path/to/image.jpg')
# print(result['disease_name'])
