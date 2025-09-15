import tensorflow as tf
import numpy as np
from pathlib import Path
import json
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

class SequenceClassifier:
    def __init__(self, num_classes):
        self.num_classes = num_classes
        self.model = self._build_model()
    
    def _build_model(self):
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(42,)),  # 21 landmarks x 2 coordinates
            tf.keras.layers.Dense(256, activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dense(self.num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        return model

def train():
    # Load data
    data_dir = Path('data/processed')
    landmarks = np.load(data_dir / 'landmarks.npy')
    labels = np.load(data_dir / 'labels.npy')
    
    # Load label mapping
    with open('models/label_map.json', 'r') as f:
        label_map = json.load(f)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        landmarks, labels, test_size=0.2, random_state=42
    )
    
    # Train model
    model = SequenceClassifier(num_classes=len(label_map))
    history = model.model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=100,
        batch_size=32,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(
                'models/checkpoints/model.h5',
                save_best_only=True
            ),
            tf.keras.callbacks.EarlyStopping(
                patience=10,
                restore_best_weights=True
            )
        ]
    )
    
    # Evaluate
    y_pred = model.model.predict(X_test)
    y_pred_classes = np.argmax(y_pred, axis=1)
    
    # Print metrics
    print("\nClassification Report:")
    print(classification_report(
        y_test, 
        y_pred_classes,
        target_names=[label_map[str(i)] for i in range(len(label_map))]
    ))

if __name__ == "__main__":
    train()