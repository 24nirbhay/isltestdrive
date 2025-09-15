import cv2
import mediapipe as mp
import numpy as np
import os
from pathlib import Path
import json
import yaml
from tqdm import tqdm

class LandmarkExtractor:
    def __init__(self, config_path='configs/config.yaml'):
        # Load config
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7
        )
        
        # Initialize paths
        self.processed_dir = Path('data/processed')
        self.processed_dir.mkdir(exist_ok=True)
        
        # Initialize label mapping
        self.label_map = {}
        self.label_counter = 0

    def process_video(self, video_path, caption_file=None):
        """Process video and extract landmarks with labels"""
        cap = cv2.VideoCapture(video_path)
        landmarks_list = []
        labels_list = []
        
        # Load captions/transcript if provided
        time_labels = self._load_captions(caption_file) if caption_file else None
        
        # Process frames
        frame_idx = 0
        pbar = tqdm(total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            # Get timestamp
            timestamp = frame_idx / cap.get(cv2.CAP_PROP_FPS)
            
            # Extract landmarks
            landmarks = self._extract_landmarks(frame)
            if landmarks is not None:
                # Get label from caption/transcript
                if time_labels:
                    label = self._get_label_at_time(time_labels, timestamp)
                else:
                    # Use simple heuristic (change every N seconds)
                    label = self._get_heuristic_label(frame_idx, cap.get(cv2.CAP_PROP_FPS))
                
                if label:
                    landmarks_list.append(landmarks)
                    labels_list.append(self._get_label_id(label))
            
            frame_idx += 1
            pbar.update(1)
        
        cap.release()
        pbar.close()
        
        return np.array(landmarks_list), np.array(labels_list)

    def _extract_landmarks(self, frame):
        """Extract hand landmarks from frame"""
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(frame_rgb)
        
        if results.multi_hand_landmarks:
            landmarks = []
            for hand_landmarks in results.multi_hand_landmarks:
                for landmark in hand_landmarks.landmark:
                    landmarks.extend([landmark.x, landmark.y])
            return np.array(landmarks)
        return None

    def _load_captions(self, caption_file):
        """Load captions/transcript with timestamps"""
        # Implement based on your caption format
        # Return dict: {timestamp: label}
        pass

    def _get_label_at_time(self, time_labels, timestamp):
        """Get label for given timestamp"""
        # Find closest timestamp in time_labels
        pass

    def _get_heuristic_label(self, frame_idx, fps):
        """Simple heuristic for labeling without captions"""
        # Change label every N seconds
        segment_duration = self.config.get('segment_duration', 3)
        segment_idx = frame_idx // (fps * segment_duration)
        return f"sign_{segment_idx}"

    def _get_label_id(self, label_text):
        """Get numeric ID for label, creating new mapping if needed"""
        if label_text not in self.label_map:
            self.label_map[label_text] = self.label_counter
            self.label_counter += 1
        return self.label_map[label_text]

    def save_data(self, landmarks, labels):
        """Save extracted data and label mapping"""
        np.save(self.processed_dir / 'landmarks.npy', landmarks)
        np.save(self.processed_dir / 'labels.npy', labels)
        
        # Save label mapping
        with open('models/label_map.json', 'w') as f:
            json.dump(self.label_map, f, indent=2)