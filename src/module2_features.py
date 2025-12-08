"""
Module 2: Intermediate Level - Classical Feature-Based Vision
Implements keypoint detection, descriptors, feature fusion, and BoVW
"""
import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
from pathlib import Path
from skimage.feature import hog, local_binary_pattern, graycomatrix, graycoprops
from scipy.spatial.distance import cdist


class KeypointDetector:
    """Keypoint detection using various algorithms"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.sift = cv2.SIFT_create(
            nfeatures=self.config['sift_nfeatures'],
            nOctaveLayers=self.config['sift_nOctaveLayers'],
            contrastThreshold=self.config['sift_contrastThreshold'],
            edgeThreshold=self.config['sift_edgeThreshold'],
            sigma=self.config['sift_sigma']
        )
        self.orb = cv2.ORB_create(nfeatures=self.config['orb_nfeatures'])
        self.fast = cv2.FastFeatureDetector_create()
    
    def detect_sift(self, img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Detect SIFT keypoints and descriptors"""
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            gray = img
        keypoints, descriptors = self.sift.detectAndCompute(gray, None)
        return keypoints, descriptors
    
    def detect_orb(self, img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Detect ORB keypoints and descriptors"""
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            gray = img
        keypoints, descriptors = self.orb.detectAndCompute(gray, None)
        return keypoints, descriptors
    
    def detect_fast(self, img: np.ndarray) -> np.ndarray:
        """Detect FAST keypoints"""
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            gray = img
        keypoints = self.fast.detect(gray, None)
        return keypoints


class FeatureExtractor:
    """Extract various feature descriptors"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.keypoint_detector = KeypointDetector(config)
    
    def extract_hog(self, img: np.ndarray) -> np.ndarray:
        """Extract HOG features"""
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            gray = img
        
        orientations = self.config['hog_orientations']
        pixels_per_cell = self.config['hog_pixels_per_cell']
        cells_per_block = self.config['hog_cells_per_block']
        
        features = hog(
            gray,
            orientations=orientations,
            pixels_per_cell=pixels_per_cell,
            cells_per_block=cells_per_block,
            feature_vector=True
        )
        return features
    
    def extract_lbp(self, img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Extract Local Binary Pattern features"""
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            gray = img
        
        radius = self.config['lbp_radius']
        n_points = self.config['lbp_n_points']
        
        lbp = local_binary_pattern(gray, n_points, radius, method='uniform')
        hist, _ = np.histogram(lbp.ravel(), bins=n_points + 2, range=(0, n_points + 2))
        hist = hist.astype(float)
        hist /= (hist.sum() + 1e-7)  # Normalize
        
        return lbp, hist
    
    def extract_glcm(self, img: np.ndarray) -> np.ndarray:
        """Extract Gray-Level Co-occurrence Matrix features"""
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            gray = img
        
        # Quantize to reduce computation
        gray = (gray / 16).astype(np.uint8)
        
        distances = self.config['glcm_distances']
        angles = self.config['glcm_angles']
        
        glcm = graycomatrix(gray, distances, angles, levels=16, symmetric=True, normed=True)
        
        # Extract properties
        properties = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']
        features = []
        for prop in properties:
            feature = graycoprops(glcm, prop).ravel()
            features.extend(feature)
        
        return np.array(features)
    
    def extract_hu_moments(self, img: np.ndarray) -> np.ndarray:
        """Extract Hu moments"""
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            gray = img
        
        moments = cv2.moments(gray)
        hu_moments = cv2.HuMoments(moments).flatten()
        
        # Log transform for scale invariance
        hu_moments = -np.sign(hu_moments) * np.log10(np.abs(hu_moments) + 1e-10)
        
        return hu_moments
    
    def extract_sift_descriptors(self, img: np.ndarray) -> np.ndarray:
        """Extract SIFT descriptors"""
        _, descriptors = self.keypoint_detector.detect_sift(img)
        if descriptors is None:
            return np.array([])
        return descriptors
    
    def extract_orb_descriptors(self, img: np.ndarray) -> np.ndarray:
        """Extract ORB descriptors"""
        _, descriptors = self.keypoint_detector.detect_orb(img)
        if descriptors is None:
            return np.array([])
        return descriptors
    
    def extract_all_features(self, img: np.ndarray) -> Dict[str, np.ndarray]:
        """Extract all feature types"""
        features = {}
        
        # HOG
        features['hog'] = self.extract_hog(img)
        
        # LBP
        _, features['lbp'] = self.extract_lbp(img)
        
        # GLCM
        features['glcm'] = self.extract_glcm(img)
        
        # Hu Moments
        features['hu_moments'] = self.extract_hu_moments(img)
        
        # SIFT descriptors (variable length)
        features['sift_descriptors'] = self.extract_sift_descriptors(img)
        
        # ORB descriptors (variable length)
        features['orb_descriptors'] = self.extract_orb_descriptors(img)
        
        return features


class BagOfVisualWords:
    """Bag of Visual Words implementation"""
    
    def __init__(self, n_clusters: int = 256):
        self.n_clusters = n_clusters
        self.kmeans = None
        self.scaler = StandardScaler()
    
    def fit(self, descriptors_list: List[np.ndarray]):
        """Train the BoVW vocabulary"""
        # Stack all descriptors
        all_descriptors = np.vstack([d for d in descriptors_list if d is not None and len(d) > 0])
        
        if len(all_descriptors) == 0:
            raise ValueError("No valid descriptors found")
        
        # Normalize descriptors
        all_descriptors = self.scaler.fit_transform(all_descriptors)
        
        # Cluster descriptors
        self.kmeans = MiniBatchKMeans(
            n_clusters=self.n_clusters,
            batch_size=4096,
            random_state=42,
            n_init=3
        )
        self.kmeans.fit(all_descriptors)
        print(f"BoVW vocabulary trained with {self.n_clusters} visual words")
    
    def transform(self, descriptors: np.ndarray) -> np.ndarray:
        """Convert descriptors to BoVW histogram"""
        if descriptors is None or len(descriptors) == 0:
            return np.zeros(self.n_clusters)
        
        # Normalize
        descriptors = self.scaler.transform(descriptors)
        
        # Assign to clusters
        words = self.kmeans.predict(descriptors)
        
        # Create histogram
        hist, _ = np.histogram(words, bins=np.arange(self.n_clusters + 1))
        hist = hist.astype(float)
        hist /= (hist.sum() + 1e-7)  # Normalize
        
        return hist


class FeatureFusion:
    """Feature fusion strategies"""
    
    @staticmethod
    def concatenate(features: Dict[str, np.ndarray]) -> np.ndarray:
        """Simple concatenation fusion"""
        fixed_features = []
        for key in ['hog', 'lbp', 'glcm', 'hu_moments']:
            if key in features:
                fixed_features.append(features[key])
        
        if len(fixed_features) == 0:
            return np.array([])
        
        return np.concatenate(fixed_features)
    
    @staticmethod
    def weighted_fusion(features: Dict[str, np.ndarray], weights: Dict[str, float]) -> np.ndarray:
        """Weighted fusion"""
        fused = []
        for key, weight in weights.items():
            if key in features:
                normalized = features[key] / (np.linalg.norm(features[key]) + 1e-7)
                fused.append(normalized * weight)
        
        if len(fused) == 0:
            return np.array([])
        
        return np.concatenate(fused)
    
    @staticmethod
    def pca_fusion(features: Dict[str, np.ndarray], n_components: int = 50) -> Tuple[np.ndarray, PCA]:
        """PCA-based fusion"""
        concatenated = FeatureFusion.concatenate(features)
        if len(concatenated) == 0:
            return np.array([]), None
        
        pca = PCA(n_components=min(n_components, len(concatenated)))
        reduced = pca.fit_transform(concatenated.reshape(1, -1))
        
        return reduced.flatten(), pca


def extract_features_batch(
    images: List[np.ndarray],
    extractor: FeatureExtractor,
    use_bovw: bool = True,
    bovw_model: Optional[BagOfVisualWords] = None
) -> Tuple[np.ndarray, Optional[BagOfVisualWords]]:
    """Extract features from a batch of images"""
    all_features = []
    sift_descriptors_list = []
    
    for img in images:
        features = extractor.extract_all_features(img)
        
        # Collect SIFT descriptors for BoVW
        if use_bovw and len(features['sift_descriptors']) > 0:
            sift_descriptors_list.append(features['sift_descriptors'])
        
        # Create fixed-length feature vector
        fixed_features = FeatureFusion.concatenate(features)
        
        # Add BoVW if available
        if use_bovw and bovw_model is not None:
            bovw_hist = bovw_model.transform(features['sift_descriptors'])
            fixed_features = np.concatenate([fixed_features, bovw_hist])
        
        all_features.append(fixed_features)
    
    # Train BoVW if needed
    if use_bovw and bovw_model is None and len(sift_descriptors_list) > 0:
        bovw_model = BagOfVisualWords(n_clusters=256)
        bovw_model.fit(sift_descriptors_list)
        
        # Re-extract features with BoVW
        all_features = []
        for img in images:
            features = extractor.extract_all_features(img)
            fixed_features = FeatureFusion.concatenate(features)
            bovw_hist = bovw_model.transform(features['sift_descriptors'])
            fixed_features = np.concatenate([fixed_features, bovw_hist])
            all_features.append(fixed_features)
    
    return np.array(all_features), bovw_model


def evaluate_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    classifier_type: str = 'svm'
) -> Dict:
    """Evaluate feature performance with classifiers"""
    # Normalize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train classifier
    if classifier_type == 'svm':
        clf = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
    elif classifier_type == 'rf':
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
    else:
        raise ValueError(f"Unknown classifier: {classifier_type}")
    
    clf.fit(X_train_scaled, y_train)
    
    # Evaluate
    train_pred = clf.predict(X_train_scaled)
    test_pred = clf.predict(X_test_scaled)
    
    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)
    
    results = {
        'classifier': classifier_type,
        'train_accuracy': train_acc,
        'test_accuracy': test_acc,
        'classification_report': classification_report(y_test, test_pred),
        'model': clf,
        'scaler': scaler
    }
    
    return results


def visualize_features(
    features: Dict[str, np.ndarray],
    save_dir: Path,
    img: Optional[np.ndarray] = None
):
    """Visualize extracted features"""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    n_features = len(features)
    fig, axes = plt.subplots(2, (n_features + 1) // 2, figsize=(15, 8))
    if n_features == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    for idx, (name, feature) in enumerate(features.items()):
        ax = axes[idx]
        if len(feature.shape) == 2:
            # 2D feature (like LBP image)
            ax.imshow(feature, cmap='gray')
            ax.set_title(f'{name.upper()}')
        else:
            # 1D feature histogram
            ax.bar(range(len(feature)), feature)
            ax.set_title(f'{name.upper()} Histogram')
            ax.set_xlabel('Bin')
            ax.set_ylabel('Frequency')
        ax.axis('off')
    
    # Hide unused subplots
    for idx in range(n_features, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_dir / 'feature_visualization.png', dpi=150, bbox_inches='tight')
    plt.close()

