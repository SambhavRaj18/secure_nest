import cv2
import numpy as np
import os

class LBPHManager:
    def __init__(self):
        self.recognizer = cv2.face.LBPHFaceRecognizer_create(radius=2, neighbors=8, grid_x=8, grid_y=8)
        self.labels_map = {}  # int label -> str name
        self.trained = False
        self.training_faces = []
        self.training_labels = []
        self.next_label = 1

    def train_identity(self, name, face_crop):
        if face_crop is None or face_crop.size == 0:
            return
        
        gray = cv2.cvtColor(face_crop, cv2.COLOR_RGB2GRAY) if len(face_crop.shape) == 3 else face_crop
        resized = cv2.resize(gray, (100, 100))
        
        target_label = None
        for lbl, n in self.labels_map.items():
            if n == name:
                target_label = lbl
                break
                
        if target_label is None:
            target_label = self.next_label
            self.labels_map[target_label] = name
            self.next_label += 1
            
        self.training_faces.append(resized)
        self.training_labels.append(target_label)
        
        if len(self.training_faces) > 0:
            self.recognizer.train(self.training_faces, np.array(self.training_labels))
            self.trained = True

    def predict_face(self, face_crop, max_distance=160.0):
        if not self.trained or face_crop is None or face_crop.size == 0:
            return None, 999.0
            
        gray = cv2.cvtColor(face_crop, cv2.COLOR_RGB2GRAY) if len(face_crop.shape) == 3 else face_crop
        resized = cv2.resize(gray, (100, 100))
        
        label, distance = self.recognizer.predict(resized)
        if label in self.labels_map:
            name = self.labels_map[label]
            import logging
            logging.info(f"   -> [LBPH] Evaluated {name} with distance: {distance:.2f}")
            if distance <= max_distance:
                return name, distance
        return None, distance

# Singleton LBPH Manager
_lbph_manager = LBPHManager()

def load_image_file(file_path):
    img = cv2.imread(file_path)
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def face_encodings(image, known_face_locations=None):
    if image is None:
        return []
    
    crops = []
    if known_face_locations:
        for loc in known_face_locations:
            y1, x2, y2, x1 = loc
            h, w, _ = image.shape
            y1, y2 = max(0, y1), min(h, y2)
            x1, x2 = max(0, x1), min(w, x2)
            if y2 > y1 and x2 > x1:
                crops.append(image[y1:y2, x1:x2])
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        face_cascade = cv2.CascadeClassifier(cascade_path)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(30, 30))
        if len(faces) > 0:
            for (x, y, w, h) in faces:
                crops.append(image[y:y+h, x:x+w])
        else:
            crops.append(image)
            
    return crops

def compare_faces(known_face_encodings, face_encoding, tolerance=0.6):
    if not known_face_encodings or face_encoding is None:
        return []
    
    predicted_name, dist = _lbph_manager.predict_face(face_encoding, max_distance=160.0)
    
    matches = []
    for item in known_face_encodings:
        if isinstance(item, tuple) or isinstance(item, list):
            target_name = item[0]
        else:
            target_name = str(item)
            
        matches.append(predicted_name == target_name if predicted_name else False)
        
    return matches
