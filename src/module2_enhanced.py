"""
Enhanced Module 2: Complete Classical Feature-Based Vision Implementation
Includes SURF, template matching, dimensionality reduction, feature selection, and ablation analysis
"""
import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional
from sklearn.cluster import MiniBatchKMeans, KMeans
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from pathlib import Path
from skimage.feature import hog, local_binary_pattern, graycomatrix, graycoprops
from scipy.spatial.distance import cdist
import seaborn as sns


class EnhancedKeypointDetector:
    """Enhanced keypoint detection with SIFT, SURF, FAST, and hybrid methods"""
    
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
        
        # SURF (if available, requires opencv-contrib)
        try:
            self.surf = cv2.xfeatures2d.SURF_create(hessianThreshold=400)
        except:
            # Fallback: use SIFT if SURF not available
            self.surf = None
            print("Note: SURF not available, using SIFT as alternative")
    
    def detect_sift(self, img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Detect SIFT keypoints and descriptors"""
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            gray = img
        keypoints, descriptors = self.sift.detectAndCompute(gray, None)
        return keypoints, descriptors
    
    def detect_surf(self, img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Detect SURF keypoints and descriptors"""
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            gray = img
        
        if self.surf is None:
            # Fallback to SIFT
            return self.detect_sift(img)
        
        keypoints, descriptors = self.surf.detectAndCompute(gray, None)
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
    
    def detect_hybrid(self, img: np.ndarray) -> Dict:
        """Hybrid keypoint detection combining multiple methods"""
        sift_kp, sift_desc = self.detect_sift(img)
        orb_kp, orb_desc = self.detect_orb(img)
        fast_kp = self.detect_fast(img)
        
        return {
            'sift': (sift_kp, sift_desc),
            'orb': (orb_kp, orb_desc),
            'fast': fast_kp,
            'total_keypoints': len(sift_kp) + len(orb_kp) + len(fast_kp)
        }


class TemplateMatcher:
    """Template matching for object recognition"""
    
    def __init__(self, method: int = cv2.TM_CCOEFF_NORMED):
        """
        Methods:
        - cv2.TM_CCOEFF_NORMED: Normalized correlation coefficient
        - cv2.TM_CCORR_NORMED: Normalized cross-correlation
        - cv2.TM_SQDIFF_NORMED: Normalized squared difference
        """
        self.method = method
    
    def match_template(
        self,
        image: np.ndarray,
        template: np.ndarray
    ) -> Tuple[float, Tuple[int, int], np.ndarray]:
        """Match template in image"""
        if len(image.shape) == 3:
            image_gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            image_gray = image
        
        if len(template.shape) == 3:
            template_gray = cv2.cvtColor(template, cv2.COLOR_RGB2GRAY)
        else:
            template_gray = template
        
        # Perform template matching
        result = cv2.matchTemplate(image_gray, template_gray, self.method)
        
        # Get best match location
        if self.method in [cv2.TM_SQDIFF, cv2.TM_SQDIFF_NORMED]:
            min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
            best_match = min_loc if self.method == cv2.TM_SQDIFF_NORMED else max_loc
            match_score = 1 - min_val if self.method == cv2.TM_SQDIFF_NORMED else min_val
        else:
            min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
            best_match = max_loc
            match_score = max_val
        
        return match_score, best_match, result
    
    def multi_scale_template_matching(
        self,
        image: np.ndarray,
        template: np.ndarray,
        scales: List[float] = [0.5, 0.75, 1.0, 1.25, 1.5]
    ) -> Tuple[float, Tuple[int, int], float]:
        """Multi-scale template matching"""
        best_score = 0
        best_location = (0, 0)
        best_scale = 1.0
        
        for scale in scales:
            scaled_template = cv2.resize(
                template,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_CUBIC
            )
            
            if scaled_template.shape[0] > image.shape[0] or scaled_template.shape[1] > image.shape[1]:
                continue
            
            score, location, _ = self.match_template(image, scaled_template)
            
            if score > best_score:
                best_score = score
                best_location = location
                best_scale = scale
        
        return best_score, best_location, best_scale


class DimensionalityReducer:
    """Dimensionality reduction and feature selection"""
    
    def __init__(self):
        self.pca = None
        self.tsne = None
        self.feature_selector = None
    
    def apply_pca(
        self,
        features: np.ndarray,
        n_components: Optional[int] = None,
        variance_threshold: float = 0.95
    ) -> Tuple[np.ndarray, PCA]:
        """Apply PCA dimensionality reduction"""
        if n_components is None:
            # Determine components to retain variance_threshold variance
            pca_temp = PCA()
            pca_temp.fit(features)
            cumsum_variance = np.cumsum(pca_temp.explained_variance_ratio_)
            n_components = np.argmax(cumsum_variance >= variance_threshold) + 1
        
        self.pca = PCA(n_components=n_components)
        reduced_features = self.pca.fit_transform(features)
        
        return reduced_features, self.pca
    
    def apply_tsne(
        self,
        features: np.ndarray,
        n_components: int = 2,
        perplexity: float = 30.0
    ) -> Tuple[np.ndarray, TSNE]:
        """Apply t-SNE for visualization"""
        # Use PCA first to reduce dimensions if too high
        if features.shape[1] > 50:
            features_pca, _ = self.apply_pca(features, n_components=50)
        else:
            features_pca = features
        
        self.tsne = TSNE(n_components=n_components, perplexity=perplexity, random_state=42)
        reduced_features = self.tsne.fit_transform(features_pca)
        
        return reduced_features, self.tsne
    
    def select_features(
        self,
        X: np.ndarray,
        y: np.ndarray,
        k: int = 50,
        method: str = 'mutual_info'
    ) -> Tuple[np.ndarray, SelectKBest]:
        """Feature selection using statistical methods"""
        if method == 'mutual_info':
            selector = SelectKBest(score_func=mutual_info_classif, k=k)
        else:
            selector = SelectKBest(score_func=f_classif, k=k)
        
        self.feature_selector = selector
        selected_features = selector.fit_transform(X, y)
        
        return selected_features, selector


class AblationAnalyzer:
    """Ablation analysis for feature combinations"""
    
    def __init__(self):
        self.results = {}
    
    def analyze_feature_combinations(
        self,
        feature_dict: Dict[str, np.ndarray],
        labels: np.ndarray,
        test_size: float = 0.2
    ) -> Dict:
        """Analyze performance of different feature combinations"""
        from sklearn.model_selection import train_test_split
        from sklearn.svm import SVC
        
        results = {}
        
        # Individual features
        for feat_name, feat_values in feature_dict.items():
            if len(feat_values.shape) == 1:
                feat_values = feat_values.reshape(-1, 1)
            
            X_train, X_test, y_train, y_test = train_test_split(
                feat_values, labels, test_size=test_size, random_state=42
            )
            
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            clf = SVC(kernel='rbf', random_state=42)
            clf.fit(X_train_scaled, y_train)
            acc = clf.score(X_test_scaled, y_test)
            
            results[feat_name] = acc
        
        # Feature combinations
        feature_names = list(feature_dict.keys())
        
        # Pairwise combinations
        for i, name1 in enumerate(feature_names):
            for name2 in feature_names[i+1:]:
                feat1 = feature_dict[name1]
                feat2 = feature_dict[name2]
                
                if len(feat1.shape) == 1:
                    feat1 = feat1.reshape(-1, 1)
                if len(feat2.shape) == 1:
                    feat2 = feat2.reshape(-1, 1)
                
                combined = np.hstack([feat1, feat2])
                
                X_train, X_test, y_train, y_test = train_test_split(
                    combined, labels, test_size=test_size, random_state=42
                )
                
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)
                
                clf = SVC(kernel='rbf', random_state=42)
                clf.fit(X_train_scaled, y_train)
                acc = clf.score(X_test_scaled, y_test)
                
                results[f"{name1}+{name2}"] = acc
        
        # All features combined
        all_features = np.hstack([
            feat.reshape(-1, 1) if len(feat.shape) == 1 else feat
            for feat in feature_dict.values()
        ])
        
        X_train, X_test, y_train, y_test = train_test_split(
            all_features, labels, test_size=test_size, random_state=42
        )
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        clf = SVC(kernel='rbf', random_state=42)
        clf.fit(X_train_scaled, y_train)
        acc = clf.score(X_test_scaled, y_test)
        
        results['All Features'] = acc
        
        self.results = results
        return results
    
    def visualize_ablation_results(self, save_path: Path):
        """Visualize ablation analysis results"""
        if not self.results:
            return
        
        sorted_results = sorted(self.results.items(), key=lambda x: x[1], reverse=True)
        methods, accuracies = zip(*sorted_results)
        
        plt.figure(figsize=(12, 8))
        plt.barh(range(len(methods)), accuracies, color='steelblue')
        plt.yticks(range(len(methods)), [m[:30] for m in methods])
        plt.xlabel('Accuracy')
        plt.title('Ablation Analysis: Feature Combination Performance')
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Ablation visualization saved to: {save_path}")


def visualize_dimensionality_reduction(
    features_2d: np.ndarray,
    labels: np.ndarray,
    method_name: str,
    save_path: Path
):
    """Visualize 2D dimensionality reduction results"""
    plt.figure(figsize=(10, 8))
    
    unique_labels = np.unique(labels)
    colors = plt.cm.Set3(np.linspace(0, 1, len(unique_labels)))
    
    for i, label in enumerate(unique_labels):
        mask = labels == label
        plt.scatter(
            features_2d[mask, 0],
            features_2d[mask, 1],
            c=[colors[i]],
            label=f'Class {label}',
            alpha=0.6,
            s=50
        )
    
    plt.xlabel('Component 1')
    plt.ylabel('Component 2')
    plt.title(f'{method_name} Visualization')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"{method_name} visualization saved to: {save_path}")

