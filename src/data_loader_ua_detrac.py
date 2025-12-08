"""
Data loading utilities for UA-DETRAC dataset
"""
import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, List, Optional, Dict
from torch.utils.data import Dataset, DataLoader
import torch
from PIL import Image
import xml.etree.ElementTree as ET
import glob
import imageio


class UA_DETRAC_Dataset(Dataset):
    """Dataset loader for UA-DETRAC videos and annotations"""
    
    def __init__(
        self,
        video_dir: Path,
        annotation_dir: Path,
        transform=None,
        max_videos: Optional[int] = None,
        frames_per_video: int = 10,
        mode: str = 'frames'  # 'frames' or 'video'
    ):
        """
        Args:
            video_dir: Directory containing video files
            annotation_dir: Directory containing XML annotation files
            transform: Optional transform to apply
            max_videos: Maximum number of videos to load
            frames_per_video: Number of frames to extract per video
            mode: 'frames' for frame-level access, 'video' for video-level
        """
        self.video_dir = Path(video_dir)
        self.annotation_dir = Path(annotation_dir)
        self.transform = transform
        self.frames_per_video = frames_per_video
        self.mode = mode
        
        # Get video files
        video_extensions = ['*.avi', '*.mp4', '*.mov']
        video_paths = []
        for ext in video_extensions:
            video_paths.extend(glob.glob(str(self.video_dir / ext)))
        
        video_paths = sorted(video_paths)
        
        if max_videos:
            video_paths = video_paths[:max_videos]
        
        self.video_paths = video_paths
        
        # Load annotations
        self.annotations = {}
        if self.annotation_dir.exists():
            for video_path in self.video_paths:
                video_name = Path(video_path).stem
                annotation_file = self.annotation_dir / f"{video_name}.xml"
                if annotation_file.exists():
                    self.annotations[video_name] = self._load_annotations(annotation_file)
        
        # Extract frames if mode is 'frames'
        if mode == 'frames':
            self.frames = []
            self.frame_annotations = []
            self._extract_frames()
    
    def _load_annotations(self, xml_file: Path) -> Dict:
        """Load XML annotations"""
        tree = ET.parse(xml_file)
        root = tree.getroot()
        
        annotations = {}
        for frame in root.findall('frame'):
            frame_num = int(frame.get('num'))
            targets = []
            for target in frame.findall('target_list/target'):
                target_id = target.get('id')
                box = target.find('box')
                if box is not None:
                    left = float(box.get('left'))
                    top = float(box.get('top'))
                    width = float(box.get('width'))
                    height = float(box.get('height'))
                    vehicle_type = target.find('attribute').get('vehicle_type') if target.find('attribute') is not None else 'car'
                    targets.append({
                        'id': target_id,
                        'bbox': [left, top, width, height],
                        'class': vehicle_type
                    })
            annotations[frame_num] = targets
        return annotations
    
    def _extract_frames(self):
        """Extract frames from videos"""
        print("Extracting frames from videos...")
        for video_path in self.video_paths:
            video_name = Path(video_path).stem
            try:
                # Read video
                cap = cv2.VideoCapture(str(video_path))
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                
                # Sample frames evenly
                frame_indices = np.linspace(0, total_frames - 1, self.frames_per_video, dtype=int)
                
                for idx in frame_indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ret, frame = cap.read()
                    if ret:
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        self.frames.append({
                            'image': frame_rgb,
                            'video_name': video_name,
                            'frame_num': idx,
                            'video_path': video_path
                        })
                        
                        # Get annotations for this frame
                        if video_name in self.annotations and idx in self.annotations[video_name]:
                            self.frame_annotations.append(self.annotations[video_name][idx])
                        else:
                            self.frame_annotations.append([])
                
                cap.release()
            except Exception as e:
                print(f"Error processing {video_path}: {e}")
                continue
    
    def __len__(self):
        if self.mode == 'frames':
            return len(self.frames)
        else:
            return len(self.video_paths)
    
    def __getitem__(self, idx):
        if self.mode == 'frames':
            frame_data = self.frames[idx]
            img = frame_data['image']
            annotations = self.frame_annotations[idx]
            
            if self.transform:
                transformed = self.transform(image=img)
                img = transformed['image']
            
            return {
                'image': img,
                'annotations': annotations,
                'video_name': frame_data['video_name'],
                'frame_num': frame_data['frame_num']
            }
        else:
            # Return video path for video-level processing
            return {
                'video_path': self.video_paths[idx],
                'video_name': Path(self.video_paths[idx]).stem,
                'annotations': self.annotations.get(Path(self.video_paths[idx]).stem, {})
            }


class ObjectDetectionDataset(Dataset):
    """Dataset for object detection task"""
    
    def __init__(
        self,
        video_dir: Path,
        annotation_dir: Path,
        transform=None,
        max_videos: Optional[int] = None,
        frames_per_video: int = 10
    ):
        self.video_dir = Path(video_dir)
        self.annotation_dir = Path(annotation_dir)
        self.transform = transform
        
        # Extract frames and annotations
        self.samples = []
        video_extensions = ['*.avi', '*.mp4', '*.mov']
        video_paths = []
        for ext in video_extensions:
            video_paths.extend(glob.glob(str(self.video_dir / ext)))
        
        if max_videos:
            video_paths = video_paths[:max_videos]
        
        print("Loading frames and annotations...")
        for video_path in video_paths:
            video_name = Path(video_path).stem
            annotation_file = self.annotation_dir / f"{video_name}.xml"
            
            cap = cv2.VideoCapture(str(video_path))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_indices = np.linspace(0, total_frames - 1, frames_per_video, dtype=int)
            
            annotations_dict = {}
            if annotation_file.exists():
                tree = ET.parse(annotation_file)
                root = tree.getroot()
                for frame in root.findall('frame'):
                    frame_num = int(frame.get('num'))
                    boxes = []
                    labels = []
                    for target in frame.findall('target_list/target'):
                        box = target.find('box')
                        if box is not None:
                            left = float(box.get('left'))
                            top = float(box.get('top'))
                            width = float(box.get('width'))
                            height = float(box.get('height'))
                            vehicle_type = target.find('attribute').get('vehicle_type') if target.find('attribute') is not None else 'car'
                            
                            # Convert to class index
                            class_map = {'car': 0, 'bus': 1, 'van': 2, 'others': 3}
                            label = class_map.get(vehicle_type.lower(), 0)
                            
                            boxes.append([left, top, left + width, top + height])
                            labels.append(label)
                    if boxes:
                        annotations_dict[frame_num] = {'boxes': boxes, 'labels': labels}
            
            for idx in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    ann = annotations_dict.get(idx, {'boxes': [], 'labels': []})
                    self.samples.append({
                        'image': frame_rgb,
                        'boxes': ann['boxes'],
                        'labels': ann['labels']
                    })
            
            cap.release()
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        img = sample['image']
        boxes = sample['boxes']
        labels = sample['labels']
        
        if self.transform:
            # Apply transform (need to handle boxes)
            transformed = self.transform(image=img, bboxes=boxes, class_labels=labels)
            img = transformed['image']
            boxes = transformed['bboxes']
            labels = transformed['class_labels']
        
        # Convert to tensors
        boxes_tensor = torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4))
        labels_tensor = torch.tensor(labels, dtype=torch.long) if labels else torch.zeros((0,), dtype=torch.long)
        
        return {
            'image': img,
            'boxes': boxes_tensor,
            'labels': labels_tensor
        }


def get_data_loader(
    dataset: Dataset,
    batch_size: int = 16,
    shuffle: bool = True,
    num_workers: int = 4
) -> DataLoader:
    """Create a DataLoader from a dataset"""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        collate_fn=collate_fn if hasattr(dataset, '__getitem__') else None
    )


def collate_fn(batch):
    """Custom collate function for object detection"""
    images = [item['image'] for item in batch]
    boxes = [item['boxes'] for item in batch]
    labels = [item['labels'] for item in batch]
    
    return {
        'images': images,
        'boxes': boxes,
        'labels': labels
    }


def load_sample_frames(
    video_dir: Path,
    n_videos: int = 3,
    frames_per_video: int = 5
) -> List[np.ndarray]:
    """Load sample frames from videos"""
    video_extensions = ['*.avi', '*.mp4', '*.mov']
    video_paths = []
    for ext in video_extensions:
        video_paths.extend(glob.glob(str(Path(video_dir) / ext)))
    
    video_paths = sorted(video_paths)[:n_videos]
    frames = []
    
    for video_path in video_paths:
        cap = cv2.VideoCapture(str(video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_indices = np.linspace(0, total_frames - 1, frames_per_video, dtype=int)
        
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        cap.release()
    
    return frames

