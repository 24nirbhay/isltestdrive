import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import json
from pathlib import Path

class SignRecognizer:
    def __init__(self):
        # Load MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Load model and labels
        self.model = tf.keras.models.load_model('models/checkpoints/model.h5')
        with open('models/label_map.json', 'r') as f:
            self.label_map = json.load(f)
        self.label_map_inv = {v: k for k, v in self.label_map.items()}
    
    def process_video(self, video_path=None):
        """Process video file or webcam feed"""
        cap = cv2.VideoCapture(video_path if video_path else 0)
        predictions = []
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Flip frame for webcam
            if video_path is None:
                frame = cv2.flip(frame, 1)
            
            # Process frame
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(frame_rgb)
            
            if results.multi_hand_landmarks:
                # Extract landmarks
                landmarks = []
                for hand_landmarks in results.multi_hand_landmarks:
                    self.mp_draw.draw_landmarks(
                        frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                    )
                    for landmark in hand_landmarks.landmark:
                        landmarks.extend([landmark.x, landmark.y])
                
                # Predict
                pred = self.model.predict(np.array([landmarks]), verbose=0)
                label_id = np.argmax(pred[0])
                label = self.label_map_inv[str(label_id)]
                confidence = pred[0][label_id]
                
                # Draw prediction
                cv2.putText(
                    frame,
                    f"{label} ({confidence:.2f})",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )
                
                predictions.append((label, confidence))
            
            cv2.imshow('Sign Recognition', frame)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC
                break
        
        cap.release()
        cv2.destroyAllWindows()
        return predictions

def main():
    recognizer = SignRecognizer()
    
    # Test on video file
    test_video = 'data/raw/test.mp4'
    if Path(test_video).exists():
        print(f"Processing test video: {test_video}")
        predictions = recognizer.process_video(test_video)
        
        # Print accuracy if ground truth available
        # TODO: Implement accuracy calculation
    
    # Interactive webcam mode
    print("\nStarting webcam feed (press ESC to quit)")
    recognizer.process_video()

if __name__ == "__main__":
    main()