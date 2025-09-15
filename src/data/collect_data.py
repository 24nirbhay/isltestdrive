import cv2
import numpy as np
import os
import json
from hand_tracker import HandTracker

class DataCollector:
    def __init__(self, save_dir='../data/raw'):
        self.tracker = HandTracker()
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.landmarks_buffer = []
        self.labels_buffer = []
        self.label_map = {}
        self.load_label_map()

    def load_label_map(self):
        map_path = '../models/label_map.json'
        if os.path.exists(map_path):
            with open(map_path, 'r') as f:
                self.label_map = json.load(f)

    def collect(self):
        cap = cv2.VideoCapture(0)
        collecting = False
        current_sign = input("Enter the sign/word to collect (e.g., 'hello'): ")
        
        # Assign new label ID
        current_label = len(self.label_map)
        self.label_map[str(current_label)] = current_sign
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Flip the frame horizontally
            frame = cv2.flip(frame, 1)
            
            landmarks, annotated_frame = self.tracker.get_landmarks(frame)
            
            # Display instructions and current sign
            cv2.putText(annotated_frame, f"Collecting: {current_sign}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(annotated_frame, "SPACE: Start/Stop Collecting", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            if collecting and len(landmarks) > 0:
                self.landmarks_buffer.append(landmarks)
                self.labels_buffer.append(current_label)
                cv2.putText(annotated_frame, "RECORDING", (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
            cv2.imshow('Data Collection', annotated_frame)
            
            key = cv2.waitKey(1)
            if key == 27:  # ESC
                break
            elif key == 32:  # SPACE
                collecting = not collecting
            elif key == ord('s'):  # Save
                self._save_data()
                print(f"Saved data for '{current_sign}'")
                current_sign = input("Enter next sign to collect (or 'q' to quit): ")
                if current_sign.lower() == 'q':
                    break
                current_label = len(self.label_map)
                self.label_map[str(current_label)] = current_sign

        cap.release()
        cv2.destroyAllWindows()
        self._save_label_map()

    def _save_data(self):
        if len(self.landmarks_buffer) > 0:
            # Save landmarks and labels
            landmarks = np.array(self.landmarks_buffer)
            labels = np.array(self.labels_buffer)
            
            # Append to existing data if it exists
            if os.path.exists(os.path.join(self.save_dir, 'landmarks.npy')):
                existing_landmarks = np.load(os.path.join(self.save_dir, 'landmarks.npy'))
                existing_labels = np.load(os.path.join(self.save_dir, 'labels.npy'))
                landmarks = np.vstack((existing_landmarks, landmarks))
                labels = np.concatenate((existing_labels, labels))
            
            np.save(os.path.join(self.save_dir, 'landmarks.npy'), landmarks)
            np.save(os.path.join(self.save_dir, 'labels.npy'), labels)
            print(f"Saved {len(self.landmarks_buffer)} new samples")
            self.landmarks_buffer = []
            self.labels_buffer = []

    def _save_label_map(self):
        with open('../models/label_map.json', 'w') as f:
            json.dump(self.label_map, f, indent=2)
        print("Label mapping saved:", self.label_map)

if __name__ == "__main__":
    collector = DataCollector()
    collector.collect()