"""
Feature Stability Analysis for Module 1
Evaluates how preprocessing pipelines affect feature stability
"""
import cv2
import numpy as np
from typing import Dict, List, Tuple
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from src.module2_features import FeatureExtractor, KeypointDetector


class FeatureStabilityAnalyzer:
    """Analyze feature stability across preprocessing pipelines"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.feature_extractor = FeatureExtractor(config)
        self.keypoint_detector = KeypointDetector(config)
    
    def extract_baseline_features(self, img: np.ndarray) -> Dict:
        """Extract baseline features from original image"""
        features = self.feature_extractor.extract_all_features(img)
        
        # Extract keypoints
        kp_sift, desc_sift = self.keypoint_detector.detect_sift(img)
        kp_orb, desc_orb = self.keypoint_detector.detect_orb(img)
        
        baseline = {
            'hog': features['hog'],
            'lbp': features['lbp'],
            'glcm': features['glcm'],
            'hu_moments': features['hu_moments'],
            'sift_keypoints': len(kp_sift) if kp_sift else 0,
            'orb_keypoints': len(kp_orb) if kp_orb else 0,
            'sift_descriptors': desc_sift if desc_sift is not None else np.array([]),
            'orb_descriptors': desc_orb if desc_orb is not None else np.array([]),
        }
        
        return baseline
    
    def compute_feature_similarity(self, feat1: np.ndarray, feat2: np.ndarray) -> float:
        """Compute similarity between two feature vectors"""
        if len(feat1) == 0 or len(feat2) == 0:
            return 0.0
        
        # Normalize
        feat1_norm = feat1 / (np.linalg.norm(feat1) + 1e-10)
        feat2_norm = feat2 / (np.linalg.norm(feat2) + 1e-10)
        
        # Cosine similarity
        similarity = np.dot(feat1_norm, feat2_norm)
        return float(similarity)
    
    def analyze_stability(
        self,
        original_img: np.ndarray,
        processed_imgs: Dict[str, np.ndarray]
    ) -> Dict:
        """Analyze feature stability across different preprocessing methods"""
        
        # Extract baseline features
        baseline = self.extract_baseline_features(original_img)
        
        stability_results = {}
        
        for method_name, processed_img in processed_imgs.items():
            # Extract features from processed image
            processed_features = self.extract_baseline_features(processed_img)
            
            # Compute stability metrics
            hog_sim = self.compute_feature_similarity(
                baseline['hog'], processed_features['hog']
            )
            lbp_sim = self.compute_feature_similarity(
                baseline['lbp'], processed_features['lbp']
            )
            glcm_sim = self.compute_feature_similarity(
                baseline['glcm'], processed_features['glcm']
            )
            hu_sim = self.compute_feature_similarity(
                baseline['hu_moments'], processed_features['hu_moments']
            )
            
            # Keypoint stability (ratio)
            sift_ratio = processed_features['sift_keypoints'] / (baseline['sift_keypoints'] + 1)
            orb_ratio = processed_features['orb_keypoints'] / (baseline['orb_keypoints'] + 1)
            
            # Descriptor matching (if available)
            descriptor_match_ratio = 0.0
            if (len(baseline['sift_descriptors']) > 0 and 
                len(processed_features['sift_descriptors']) > 0):
                # Simple matching based on descriptor similarity
                matches = 0
                min_len = min(len(baseline['sift_descriptors']), 
                             len(processed_features['sift_descriptors']))
                for i in range(min(min_len, 10)):  # Sample first 10
                    desc1 = baseline['sift_descriptors'][i]
                    desc2 = processed_features['sift_descriptors'][i]
                    if len(desc1) == len(desc2):
                        sim = self.compute_feature_similarity(desc1, desc2)
                        if sim > 0.8:  # Threshold for match
                            matches += 1
                descriptor_match_ratio = matches / min_len if min_len > 0 else 0.0
            
            stability_results[method_name] = {
                'hog_similarity': hog_sim,
                'lbp_similarity': lbp_sim,
                'glcm_similarity': glcm_sim,
                'hu_moments_similarity': hu_sim,
                'sift_keypoint_ratio': sift_ratio,
                'orb_keypoint_ratio': orb_ratio,
                'descriptor_match_ratio': descriptor_match_ratio,
                'overall_stability': np.mean([
                    hog_sim, lbp_sim, glcm_sim, hu_sim,
                    min(sift_ratio, 1.0), min(orb_ratio, 1.0)
                ])
            }
        
        return stability_results


def generate_stability_report(
    stability_results: Dict,
    save_path: Path
):
    """Generate feature stability report"""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    report = []
    report.append("=" * 80)
    report.append("FEATURE STABILITY ANALYSIS REPORT")
    report.append("=" * 80)
    report.append("")
    report.append("This report analyzes how different preprocessing methods affect")
    report.append("feature extraction stability and consistency.")
    report.append("")
    report.append("=" * 80)
    report.append("")
    
    # Summary table
    report.append("SUMMARY TABLE")
    report.append("-" * 80)
    report.append(f"{'Method':<25} {'Overall Stability':<20} {'HOG':<10} {'LBP':<10} {'SIFT KP':<10}")
    report.append("-" * 80)
    
    for method, metrics in stability_results.items():
        report.append(
            f"{method:<25} {metrics['overall_stability']:<20.4f} "
            f"{metrics['hog_similarity']:<10.4f} {metrics['lbp_similarity']:<10.4f} "
            f"{metrics['sift_keypoint_ratio']:<10.4f}"
        )
    
    report.append("")
    report.append("=" * 80)
    report.append("DETAILED METRICS")
    report.append("=" * 80)
    report.append("")
    
    for method, metrics in stability_results.items():
        report.append(f"Method: {method}")
        report.append("-" * 40)
        report.append(f"  HOG Similarity:           {metrics['hog_similarity']:.4f}")
        report.append(f"  LBP Similarity:           {metrics['lbp_similarity']:.4f}")
        report.append(f"  GLCM Similarity:          {metrics['glcm_similarity']:.4f}")
        report.append(f"  Hu Moments Similarity:    {metrics['hu_moments_similarity']:.4f}")
        report.append(f"  SIFT Keypoint Ratio:      {metrics['sift_keypoint_ratio']:.4f}")
        report.append(f"  ORB Keypoint Ratio:       {metrics['orb_keypoint_ratio']:.4f}")
        report.append(f"  Descriptor Match Ratio:   {metrics['descriptor_match_ratio']:.4f}")
        report.append(f"  Overall Stability Score:  {metrics['overall_stability']:.4f}")
        report.append("")
    
    # Interpretation
    report.append("=" * 80)
    report.append("INTERPRETATION")
    report.append("=" * 80)
    report.append("")
    report.append("Stability Score Interpretation:")
    report.append("  - 0.9 - 1.0: Excellent stability (features preserved)")
    report.append("  - 0.7 - 0.9: Good stability (minor variations)")
    report.append("  - 0.5 - 0.7: Moderate stability (noticeable changes)")
    report.append("  - 0.0 - 0.5: Low stability (significant feature loss)")
    report.append("")
    
    # Find best and worst methods
    sorted_methods = sorted(
        stability_results.items(),
        key=lambda x: x[1]['overall_stability'],
        reverse=True
    )
    
    if sorted_methods:
        best_method, best_metrics = sorted_methods[0]
        worst_method, worst_metrics = sorted_methods[-1]
        
        report.append("Best Performing Method:")
        report.append(f"  {best_method}: {best_metrics['overall_stability']:.4f}")
        report.append("")
        report.append("Worst Performing Method:")
        report.append(f"  {worst_method}: {worst_metrics['overall_stability']:.4f}")
        report.append("")
    
    report.append("=" * 80)
    
    # Write report
    with open(save_path, 'w') as f:
        f.write('\n'.join(report))
    
    print(f"Feature stability report saved to: {save_path}")


def visualize_stability_results(
    stability_results: Dict,
    save_path: Path
):
    """Visualize feature stability results"""
    methods = list(stability_results.keys())
    stability_scores = [stability_results[m]['overall_stability'] for m in methods]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Overall stability bar chart
    ax1 = axes[0, 0]
    ax1.barh(methods, stability_scores, color='steelblue')
    ax1.set_xlabel('Overall Stability Score')
    ax1.set_title('Feature Stability Across Preprocessing Methods')
    ax1.set_xlim(0, 1)
    ax1.grid(axis='x', alpha=0.3)
    
    # Feature-wise comparison
    ax2 = axes[0, 1]
    feature_names = ['HOG', 'LBP', 'GLCM', 'Hu Moments']
    x = np.arange(len(feature_names))
    width = 0.8 / len(methods)
    
    for i, method in enumerate(methods):
        scores = [
            stability_results[method]['hog_similarity'],
            stability_results[method]['lbp_similarity'],
            stability_results[method]['glcm_similarity'],
            stability_results[method]['hu_moments_similarity'],
        ]
        offset = (i - len(methods)/2 + 0.5) * width
        ax2.bar(x + offset, scores, width, label=method[:15])
    
    ax2.set_xlabel('Feature Type')
    ax2.set_ylabel('Similarity Score')
    ax2.set_title('Feature-Wise Stability Comparison')
    ax2.set_xticks(x)
    ax2.set_xticklabels(feature_names)
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax2.set_ylim(0, 1)
    ax2.grid(axis='y', alpha=0.3)
    
    # Keypoint stability
    ax3 = axes[1, 0]
    sift_ratios = [stability_results[m]['sift_keypoint_ratio'] for m in methods]
    orb_ratios = [stability_results[m]['orb_keypoint_ratio'] for m in methods]
    
    x_pos = np.arange(len(methods))
    ax3.bar(x_pos - 0.2, sift_ratios, 0.4, label='SIFT', alpha=0.8)
    ax3.bar(x_pos + 0.2, orb_ratios, 0.4, label='ORB', alpha=0.8)
    ax3.set_xlabel('Preprocessing Method')
    ax3.set_ylabel('Keypoint Ratio')
    ax3.set_title('Keypoint Detection Stability')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([m[:15] for m in methods], rotation=45, ha='right')
    ax3.legend()
    ax3.grid(axis='y', alpha=0.3)
    
    # Heatmap
    ax4 = axes[1, 1]
    metrics_matrix = []
    metric_names = ['HOG', 'LBP', 'GLCM', 'Hu', 'SIFT KP', 'ORB KP']
    
    for method in methods:
        row = [
            stability_results[method]['hog_similarity'],
            stability_results[method]['lbp_similarity'],
            stability_results[method]['glcm_similarity'],
            stability_results[method]['hu_moments_similarity'],
            min(stability_results[method]['sift_keypoint_ratio'], 1.0),
            min(stability_results[method]['orb_keypoint_ratio'], 1.0),
        ]
        metrics_matrix.append(row)
    
    im = ax4.imshow(metrics_matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
    ax4.set_xticks(range(len(metric_names)))
    ax4.set_xticklabels(metric_names)
    ax4.set_yticks(range(len(methods)))
    ax4.set_yticklabels([m[:15] for m in methods])
    ax4.set_title('Stability Heatmap')
    plt.colorbar(im, ax=ax4, label='Stability Score')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Stability visualization saved to: {save_path}")

