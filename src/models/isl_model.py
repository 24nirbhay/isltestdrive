import tensorflow as tf
from tensorflow.keras import layers, models
import json
import os

class ISLModel:
    def __init__(self, num_classes):
        self.num_classes = num_classes
        self.model = self._build_model()
        self.label_map = {}
        self.label_map_path = '../models/label_map.json'

    def _build_model(self):
        model = models.Sequential([
            layers.Input(shape=(42,)),  # 21 landmarks x 2 coordinates
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        return model

    def update_label_map(self, label_text, label_id):
        """Update the mapping between text labels and numeric IDs"""
        self.label_map[str(label_id)] = label_text
        self._save_label_map()

    def _save_label_map(self):
        """Save label mapping to JSON file"""
        with open(self.label_map_path, 'w') as f:
            json.dump(self.label_map, f, indent=2)

    def load_label_map(self):
        """Load existing label mapping"""
        if os.path.exists(self.label_map_path):
            with open(self.label_map_path, 'r') as f:
                self.label_map = json.load(f)