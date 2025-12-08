"""
Module 3: Geometric and Temporal Extensions
Object tracking, image registration, and temporal analysis
"""
import cv2
import numpy as np
import torch
from typing import Dict, List, Tuple, Optional
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment


class ObjectTracker:
    """Multi-object tracking using Kalman filter and Hungarian algorithm"""
    
    def __init__(
        self,
        max_disappeared: int = 5,
        max_distance: float = 50.0
    ):
        self.next_id = 0
        self.objects = {}
        self.disappeared = {}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
    
    def update(self, detections: List[Dict]) -> List[Dict]:
        """
        Update tracker with new detections
        Args:
            detections: List of dicts with 'bbox' (x, y, w, h) and 'class'
        Returns:
            List of tracked objects with 'id', 'bbox', 'class'
        """
        if len(detections) == 0:
            # Mark all objects as disappeared
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self._deregister(object_id)
            return []
        
        # Initialize centroids for existing objects
        if len(self.objects) == 0:
            for det in detections:
                self._register(det)
        else:
            # Match detections to existing objects
            object_ids = list(self.objects.keys())
            object_centroids = np.array([
                self.objects[obj_id]['centroid'] for obj_id in object_ids
            ])
            
            detection_centroids = np.array([
                self._centroid(det['bbox']) for det in detections
            ])
            
            # Calculate distance matrix
            D = cdist(object_centroids, detection_centroids)
            
            # Hungarian algorithm for optimal assignment
            rows, cols = linear_sum_assignment(D)
            
            used_object_ids = set()
            used_detection_indices = set()
            
            # Update matched objects
            for (row, col) in zip(rows, cols):
                if D[row, col] <= self.max_distance:
                    object_id = object_ids[row]
                    self.objects[object_id]['bbox'] = detections[col]['bbox']
                    self.objects[object_id]['centroid'] = detection_centroids[col]
                    self.objects[object_id]['class'] = detections[col]['class']
                    self.disappeared[object_id] = 0
                    used_object_ids.add(object_id)
                    used_detection_indices.add(col)
            
            # Handle unmatched objects and detections
            unused_object_ids = set(object_ids) - used_object_ids
            unused_detection_indices = set(range(len(detections))) - used_detection_indices
            
            # Mark unmatched objects as disappeared
            for object_id in unused_object_ids:
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self._deregister(object_id)
            
            # Register new detections
            for idx in unused_detection_indices:
                self._register(detections[idx])
        
        # Return tracked objects
        tracked = []
        for object_id, obj in self.objects.items():
            tracked.append({
                'id': object_id,
                'bbox': obj['bbox'],
                'class': obj['class'],
                'centroid': obj['centroid']
            })
        
        return tracked
    
    def _register(self, detection: Dict):
        """Register a new object"""
        self.objects[self.next_id] = {
            'bbox': detection['bbox'],
            'centroid': self._centroid(detection['bbox']),
            'class': detection.get('class', 0)
        }
        self.disappeared[self.next_id] = 0
        self.next_id += 1
    
    def _deregister(self, object_id: int):
        """Deregister an object"""
        del self.objects[object_id]
        del self.disappeared[object_id]
    
    def _centroid(self, bbox: Tuple) -> np.ndarray:
        """Calculate centroid of bounding box"""
        x, y, w, h = bbox
        return np.array([x + w/2, y + h/2])


class ImageRegistration:
    """Image registration using feature matching"""
    
    def __init__(self, method: str = 'sift'):
        self.method = method
        if method == 'sift':
            self.detector = cv2.SIFT_create()
        elif method == 'orb':
            self.detector = cv2.ORB_create()
        else:
            raise ValueError(f"Unknown method: {method}")
        
        self.matcher = cv2.BFMatcher()
    
    def register(
        self,
        reference: np.ndarray,
        moving: np.ndarray,
        min_matches: int = 10
    ) -> Tuple[np.ndarray, Dict]:
        """Register moving image to reference image"""
        # Convert to grayscale if needed
        if len(reference.shape) == 3:
            ref_gray = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
        else:
            ref_gray = reference
        
        if len(moving.shape) == 3:
            mov_gray = cv2.cvtColor(moving, cv2.COLOR_RGB2GRAY)
        else:
            mov_gray = moving
        
        # Detect keypoints and descriptors
        kp1, desc1 = self.detector.detectAndCompute(ref_gray, None)
        kp2, desc2 = self.detector.detectAndCompute(mov_gray, None)
        
        if desc1 is None or desc2 is None:
            return moving, {'matches': 0, 'success': False}
        
        # Match descriptors
        if self.method == 'sift':
            matches = self.matcher.knnMatch(desc1, desc2, k=2)
            # Lowe's ratio test
            good_matches = []
            for m, n in matches:
                if m.distance < 0.7 * n.distance:
                    good_matches.append(m)
        else:
            matches = self.matcher.match(desc1, desc2)
            good_matches = sorted(matches, key=lambda x: x.distance)[:50]
        
        if len(good_matches) < min_matches:
            return moving, {'matches': len(good_matches), 'success': False}
        
        # Extract matched points
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        
        # Find homography
        H, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)
        
        if H is None:
            return moving, {'matches': len(good_matches), 'success': False}
        
        # Warp moving image
        h, w = ref_gray.shape[:2]
        registered = cv2.warpPerspective(moving, H, (w, h))
        
        return registered, {
            'matches': len(good_matches),
            'homography': H,
            'success': True
        }


class TemporalAnalyzer:
    """Temporal analysis for video sequences"""
    
    def __init__(self, window_size: int = 5):
        self.window_size = window_size
        self.history = []
    
    def analyze_trajectory(
        self,
        detections: List[Dict],
        frame_number: int
    ) -> Dict:
        """Analyze object trajectories"""
        # Store current frame
        self.history.append({
            'frame': frame_number,
            'detections': detections
        })
        
        # Keep only recent history
        if len(self.history) > self.window_size:
            self.history.pop(0)
        
        # Calculate velocities and accelerations
        if len(self.history) >= 2:
            velocities = []
            for i in range(1, len(self.history)):
                prev_dets = {d['id']: d for d in self.history[i-1]['detections']}
                curr_dets = {d['id']: d for d in self.history[i]['detections']}
                
                for obj_id, curr_det in curr_dets.items():
                    if obj_id in prev_dets:
                        prev_centroid = prev_dets[obj_id]['centroid']
                        curr_centroid = curr_det['centroid']
                        velocity = curr_centroid - prev_centroid
                        velocities.append({
                            'id': obj_id,
                            'velocity': velocity,
                            'speed': np.linalg.norm(velocity)
                        })
            
            return {
                'velocities': velocities,
                'average_speed': np.mean([v['speed'] for v in velocities]) if velocities else 0
            }
        
        return {'velocities': [], 'average_speed': 0}
    
    def predict_next_position(
        self,
        object_id: int,
        current_position: np.ndarray
    ) -> np.ndarray:
        """Predict next position based on trajectory"""
        if len(self.history) < 2:
            return current_position
        
        # Get recent positions for this object
        positions = []
        for frame_data in self.history[-3:]:
            for det in frame_data['detections']:
                if det['id'] == object_id:
                    positions.append(det['centroid'])
                    break
        
        if len(positions) < 2:
            return current_position
        
        # Simple linear prediction
        if len(positions) >= 2:
            velocity = positions[-1] - positions[-2]
            predicted = current_position + velocity
            return predicted
        
        return current_position


class StereoVision:
    """Stereo vision for depth estimation"""
    
    def __init__(self):
        self.stereo = cv2.StereoBM_create(numDisparities=16, blockSize=15)
    
    def compute_disparity(
        self,
        left_image: np.ndarray,
        right_image: np.ndarray
    ) -> np.ndarray:
        """Compute disparity map from stereo pair"""
        # Convert to grayscale
        if len(left_image.shape) == 3:
            left_gray = cv2.cvtColor(left_image, cv2.COLOR_RGB2GRAY)
        else:
            left_gray = left_image
        
        if len(right_image.shape) == 3:
            right_gray = cv2.cvtColor(right_image, cv2.COLOR_RGB2GRAY)
        else:
            right_gray = right_image
        
        # Compute disparity
        disparity = self.stereo.compute(left_gray, right_gray)
        
        # Normalize for visualization
        disparity_normalized = cv2.normalize(
            disparity,
            None,
            alpha=0,
            beta=255,
            norm_type=cv2.NORM_MINMAX,
            dtype=cv2.CV_8U
        )
        
        return disparity_normalized
    
    def depth_from_disparity(
        self,
        disparity: np.ndarray,
        baseline: float = 1.0,
        focal_length: float = 1000.0
    ) -> np.ndarray:
        """Convert disparity to depth"""
        # Avoid division by zero
        disparity = np.maximum(disparity, 1e-6)
        depth = (baseline * focal_length) / disparity
        return depth


def visualize_tracking(
    image: np.ndarray,
    tracked_objects: List[Dict],
    save_path: Optional[Path] = None
) -> np.ndarray:
    """Visualize tracked objects"""
    vis_image = image.copy()
    
    colors = [
        (255, 0, 0),    # Red
        (0, 255, 0),    # Green
        (0, 0, 255),    # Blue
        (255, 255, 0),  # Cyan
        (255, 0, 255),  # Magenta
        (0, 255, 255),  # Yellow
    ]
    
    for obj in tracked_objects:
        obj_id = obj['id']
        bbox = obj['bbox']
        centroid = obj['centroid']
        obj_class = obj.get('class', 0)
        
        x, y, w, h = bbox
        color = colors[obj_id % len(colors)]
        
        # Draw bounding box
        cv2.rectangle(vis_image, (x, y), (x + w, y + h), color, 2)
        
        # Draw ID and class
        label = f"ID:{obj_id} C:{obj_class}"
        cv2.putText(
            vis_image,
            label,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )
        
        # Draw centroid
        cv2.circle(vis_image, tuple(centroid.astype(int)), 5, color, -1)
    
    if save_path:
        plt.figure(figsize=(12, 8))
        plt.imshow(vis_image)
        plt.axis('off')
        plt.title('Object Tracking Visualization')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    return vis_image
