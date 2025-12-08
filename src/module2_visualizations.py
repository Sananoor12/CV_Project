"""
Module 2: Comprehensive Visualization Module
Generates all charts, outputs, and visualizations for every feature extraction technique
"""
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from pathlib import Path
from typing import Dict, List, Tuple
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


class Module2Visualizer:
    """Comprehensive visualizer for Module 2"""
    
    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        sns.set_style("whitegrid")
        plt.rcParams['figure.dpi'] = 150
        plt.rcParams['savefig.dpi'] = 150
    
    def visualize_sift_keypoints(
        self,
        image: np.ndarray,
        keypoints: List,
        descriptors: np.ndarray,
        save_path: Path
    ):
        """Visualize SIFT keypoints with statistics"""
        fig = plt.figure(figsize=(18, 12))
        gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
        
        # Image with keypoints
        ax1 = fig.add_subplot(gs[0, :2])
        img_with_kp = image.copy()
        for kp in keypoints[:100]:  # Show first 100
            x, y = int(kp.pt[0]), int(kp.pt[1])
            cv2.circle(img_with_kp, (x, y), int(kp.size), (0, 255, 0), 2)
            cv2.circle(img_with_kp, (x, y), 2, (255, 0, 0), -1)
        ax1.imshow(img_with_kp)
        ax1.set_title(f'SIFT Keypoints Detection\nTotal: {len(keypoints)} keypoints', 
                     fontsize=12, fontweight='bold')
        ax1.axis('off')
        
        # Keypoint scale distribution
        ax2 = fig.add_subplot(gs[0, 2])
        scales = [kp.size for kp in keypoints]
        ax2.hist(scales, bins=30, color='blue', alpha=0.7, edgecolor='black')
        ax2.set_xlabel('Scale', fontsize=10)
        ax2.set_ylabel('Frequency', fontsize=10)
        ax2.set_title('Scale Distribution', fontsize=11, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        # Descriptor statistics
        if descriptors is not None and len(descriptors) > 0:
            ax3 = fig.add_subplot(gs[1, 0])
            desc_mean = descriptors.mean(axis=0)
            ax3.plot(desc_mean, linewidth=2, color='green')
            ax3.set_xlabel('Descriptor Dimension', fontsize=10)
            ax3.set_ylabel('Mean Value', fontsize=10)
            ax3.set_title('Mean Descriptor\n(128 dimensions)', fontsize=11, fontweight='bold')
            ax3.grid(True, alpha=0.3)
            
            ax4 = fig.add_subplot(gs[1, 1])
            desc_std = descriptors.std(axis=0)
            ax4.plot(desc_std, linewidth=2, color='red')
            ax4.set_xlabel('Descriptor Dimension', fontsize=10)
            ax4.set_ylabel('Std Dev', fontsize=10)
            ax4.set_title('Descriptor Std Dev', fontsize=11, fontweight='bold')
            ax4.grid(True, alpha=0.3)
            
            # Descriptor similarity matrix (sample)
            ax5 = fig.add_subplot(gs[1, 2])
            sample_size = min(50, len(descriptors))
            sample_desc = descriptors[:sample_size]
            similarity = np.dot(sample_desc, sample_desc.T)
            im = ax5.imshow(similarity, cmap='viridis')
            ax5.set_title(f'Descriptor Similarity\n({sample_size}×{sample_size})', 
                         fontsize=11, fontweight='bold')
            plt.colorbar(im, ax=ax5)
        
        plt.suptitle('SIFT Feature Detection Analysis', fontsize=16, fontweight='bold')
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close()
    
    def visualize_surf_keypoints(
        self,
        image: np.ndarray,
        keypoints: List,
        descriptors: np.ndarray,
        save_path: Path
    ):
        """Visualize SURF keypoints"""
        fig = plt.figure(figsize=(18, 12))
        gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
        
        # Image with keypoints
        ax1 = fig.add_subplot(gs[0, :2])
        img_with_kp = image.copy()
        for kp in keypoints[:100]:
            x, y = int(kp.pt[0]), int(kp.pt[1])
            cv2.circle(img_with_kp, (x, y), int(kp.size), (0, 255, 0), 2)
            cv2.circle(img_with_kp, (x, y), 2, (255, 0, 0), -1)
        ax1.imshow(img_with_kp)
        ax1.set_title(f'SURF Keypoints Detection\nTotal: {len(keypoints)} keypoints',
                     fontsize=12, fontweight='bold')
        ax1.axis('off')
        
        # Response distribution
        ax2 = fig.add_subplot(gs[0, 2])
        responses = [kp.response for kp in keypoints]
        ax2.hist(responses, bins=30, color='orange', alpha=0.7, edgecolor='black')
        ax2.set_xlabel('Response Strength', fontsize=10)
        ax2.set_ylabel('Frequency', fontsize=10)
        ax2.set_title('Response Distribution', fontsize=11, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        if descriptors is not None and len(descriptors) > 0:
            # Descriptor analysis
            ax3 = fig.add_subplot(gs[1, 0])
            desc_mean = descriptors.mean(axis=0)
            ax3.plot(desc_mean, linewidth=2, color='green')
            ax3.set_xlabel('Descriptor Dimension', fontsize=10)
            ax3.set_ylabel('Mean Value', fontsize=10)
            ax3.set_title('Mean Descriptor\n(64 dimensions)', fontsize=11, fontweight='bold')
            ax3.grid(True, alpha=0.3)
            
            ax4 = fig.add_subplot(gs[1, 1])
            desc_std = descriptors.std(axis=0)
            ax4.plot(desc_std, linewidth=2, color='red')
            ax4.set_xlabel('Descriptor Dimension', fontsize=10)
            ax4.set_ylabel('Std Dev', fontsize=10)
            ax4.set_title('Descriptor Std Dev', fontsize=11, fontweight='bold')
            ax4.grid(True, alpha=0.3)
            
            # Laplacian sign distribution
            ax5 = fig.add_subplot(gs[1, 2])
            laplacians = [kp.class_id for kp in keypoints]
            unique, counts = np.unique(laplacians, return_counts=True)
            ax5.bar(unique, counts, color=['blue', 'red'], alpha=0.7)
            ax5.set_xlabel('Laplacian Sign', fontsize=10)
            ax5.set_ylabel('Count', fontsize=10)
            ax5.set_title('Laplacian Sign Distribution', fontsize=11, fontweight='bold')
            ax5.set_xticks([-1, 1])
            ax5.set_xticklabels(['Dark', 'Bright'])
            ax5.grid(True, alpha=0.3, axis='y')
        
        plt.suptitle('SURF Feature Detection Analysis', fontsize=16, fontweight='bold')
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close()
    
    def visualize_hog_features(
        self,
        image: np.ndarray,
        hog_features: np.ndarray,
        hog_image: np.ndarray,
        save_path: Path
    ):
        """Visualize HOG features"""
        fig = plt.figure(figsize=(18, 12))
        gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
        
        # Original image
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(image)
        ax1.set_title('Original Image', fontsize=12, fontweight='bold')
        ax1.axis('off')
        
        # HOG visualization
        ax2 = fig.add_subplot(gs[0, 1])
        # Normalize hog_image if needed
        if hog_image is not None:
            if hog_image.max() > 255 or hog_image.dtype != np.uint8:
                hog_image_display = ((hog_image - hog_image.min()) / 
                                    (hog_image.max() - hog_image.min() + 1e-6) * 255).astype(np.uint8)
            else:
                hog_image_display = hog_image.astype(np.uint8)
            ax2.imshow(hog_image_display, cmap='gray')
        else:
            ax2.text(0.5, 0.5, 'HOG Image\nNot Available', 
                    ha='center', va='center', transform=ax2.transAxes, fontsize=12)
        ax2.set_title('HOG Visualization', fontsize=12, fontweight='bold')
        ax2.axis('off')
        
        # Overlay
        ax3 = fig.add_subplot(gs[0, 2])
        if hog_image is not None:
            overlay = image.copy()
            if len(overlay.shape) == 3:
                overlay = cv2.cvtColor(overlay, cv2.COLOR_RGB2GRAY)
            overlay = cv2.resize(overlay, hog_image.shape[::-1])
            # Ensure both are same type and range
            overlay = overlay.astype(np.float32)
            # Normalize hog_image to 0-255 range
            if hog_image.max() > 255:
                hog_image_norm = ((hog_image - hog_image.min()) / 
                                 (hog_image.max() - hog_image.min() + 1e-6) * 255).astype(np.float32)
            else:
                hog_image_norm = hog_image.astype(np.float32)
            overlay = cv2.addWeighted(overlay, 0.7, hog_image_norm, 0.3, 0)
            overlay = np.clip(overlay, 0, 255).astype(np.uint8)
            ax3.imshow(overlay, cmap='gray')
        else:
            ax3.text(0.5, 0.5, 'Overlay\nNot Available', 
                    ha='center', va='center', transform=ax3.transAxes, fontsize=12)
        ax3.set_title('HOG Overlay', fontsize=12, fontweight='bold')
        ax3.axis('off')
        
        # Feature vector histogram
        ax4 = fig.add_subplot(gs[1, 0])
        ax4.hist(hog_features, bins=50, color='green', alpha=0.7, edgecolor='black')
        ax4.set_xlabel('Feature Value', fontsize=10)
        ax4.set_ylabel('Frequency', fontsize=10)
        ax4.set_title(f'HOG Feature Distribution\n({len(hog_features)} dimensions)', 
                     fontsize=11, fontweight='bold')
        ax4.grid(True, alpha=0.3)
        
        # Feature magnitude by orientation
        ax5 = fig.add_subplot(gs[1, 1])
        # Assuming 9 orientations, reshape features
        if len(hog_features) % 9 == 0:
            n_cells = len(hog_features) // 9
            hog_reshaped = hog_features.reshape(n_cells, 9)
            orientation_magnitudes = hog_reshaped.sum(axis=0)
            angles = np.arange(0, 180, 20)
            ax5.bar(angles, orientation_magnitudes, color='blue', alpha=0.7)
            ax5.set_xlabel('Orientation (degrees)', fontsize=10)
            ax5.set_ylabel('Total Magnitude', fontsize=10)
            ax5.set_title('Orientation Distribution', fontsize=11, fontweight='bold')
            ax5.grid(True, alpha=0.3, axis='y')
        
        # Feature statistics
        ax6 = fig.add_subplot(gs[1, 2])
        stats = {
            'Mean': hog_features.mean(),
            'Std': hog_features.std(),
            'Min': hog_features.min(),
            'Max': hog_features.max()
        }
        metrics = list(stats.keys())
        values = list(stats.values())
        ax6.bar(metrics, values, color=['blue', 'green', 'red', 'orange'], alpha=0.7)
        ax6.set_ylabel('Value', fontsize=10)
        ax6.set_title('Feature Statistics', fontsize=11, fontweight='bold')
        ax6.tick_params(axis='x', rotation=45)
        ax6.grid(True, alpha=0.3, axis='y')
        
        plt.suptitle('HOG Feature Analysis', fontsize=16, fontweight='bold')
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close()
    
    def visualize_lbp_features(
        self,
        image: np.ndarray,
        lbp_image: np.ndarray,
        lbp_histogram: np.ndarray,
        save_path: Path
    ):
        """Visualize LBP features"""
        fig = plt.figure(figsize=(18, 12))
        gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
        
        # Original
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(image)
        ax1.set_title('Original Image', fontsize=12, fontweight='bold')
        ax1.axis('off')
        
        # LBP image
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.imshow(lbp_image, cmap='gray')
        ax2.set_title('LBP Pattern Image', fontsize=12, fontweight='bold')
        ax2.axis('off')
        
        # Overlay
        ax3 = fig.add_subplot(gs[0, 2])
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        # Ensure both are same type and range
        gray_float = gray.astype(np.float32)
        lbp_float = lbp_image.astype(np.float32)
        # Normalize lbp_image to 0-255 range if needed
        if lbp_float.max() > 255:
            lbp_float = (lbp_float / lbp_float.max() * 255).astype(np.float32)
        overlay = cv2.addWeighted(gray_float, 0.6, lbp_float, 0.4, 0)
        overlay = np.clip(overlay, 0, 255).astype(np.uint8)
        ax3.imshow(overlay, cmap='gray')
        ax3.set_title('LBP Overlay', fontsize=12, fontweight='bold')
        ax3.axis('off')
        
        # LBP histogram
        ax4 = fig.add_subplot(gs[1, 0])
        ax4.bar(range(len(lbp_histogram)), lbp_histogram, color='purple', alpha=0.7, edgecolor='black')
        ax4.set_xlabel('LBP Pattern Code', fontsize=10)
        ax4.set_ylabel('Frequency', fontsize=10)
        ax4.set_title(f'LBP Histogram\n({len(lbp_histogram)} bins)', fontsize=11, fontweight='bold')
        ax4.grid(True, alpha=0.3, axis='y')
        
        # Pattern distribution (top patterns)
        ax5 = fig.add_subplot(gs[1, 1])
        top_n = min(10, len(lbp_histogram))
        top_indices = np.argsort(lbp_histogram)[-top_n:][::-1]
        top_values = lbp_histogram[top_indices]
        ax5.barh(range(top_n), top_values, color='orange', alpha=0.7)
        ax5.set_yticks(range(top_n))
        ax5.set_yticklabels([f'Pattern {i}' for i in top_indices])
        ax5.set_xlabel('Frequency', fontsize=10)
        ax5.set_title('Top LBP Patterns', fontsize=11, fontweight='bold')
        ax5.grid(True, alpha=0.3, axis='x')
        
        # Uniform vs non-uniform patterns
        ax6 = fig.add_subplot(gs[1, 2])
        # Count uniform patterns (patterns with ≤2 transitions)
        uniform_count = 0
        non_uniform_count = 0
        for i, count in enumerate(lbp_histogram):
            # Check if pattern is uniform (simplified)
            binary = format(i, '08b')
            transitions = sum(binary[j] != binary[(j+1)%8] for j in range(8))
            if transitions <= 2:
                uniform_count += count
            else:
                non_uniform_count += count
        
        ax6.bar(['Uniform', 'Non-Uniform'], [uniform_count, non_uniform_count], 
               color=['green', 'red'], alpha=0.7)
        ax6.set_ylabel('Count', fontsize=10)
        ax6.set_title('Pattern Uniformity', fontsize=11, fontweight='bold')
        ax6.grid(True, alpha=0.3, axis='y')
        
        plt.suptitle('LBP Feature Analysis', fontsize=16, fontweight='bold')
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close()
    
    def visualize_glcm_features(
        self,
        image: np.ndarray,
        glcm_features: Dict,
        glcm_matrix: np.ndarray,
        save_path: Path
    ):
        """Visualize GLCM features"""
        fig = plt.figure(figsize=(18, 14))
        gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)
        
        # Original image
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(image)
        ax1.set_title('Original Image', fontsize=12, fontweight='bold')
        ax1.axis('off')
        
        # GLCM matrix visualization
        ax2 = fig.add_subplot(gs[0, 1])
        im = ax2.imshow(np.log(glcm_matrix + 1), cmap='hot')
        ax2.set_title('GLCM Matrix\n(log scale)', fontsize=12, fontweight='bold')
        plt.colorbar(im, ax=ax2)
        
        # Normalized GLCM
        ax3 = fig.add_subplot(gs[0, 2])
        glcm_norm = glcm_matrix / (glcm_matrix.sum() + 1e-10)
        im = ax3.imshow(glcm_norm, cmap='viridis')
        ax3.set_title('Normalized GLCM', fontsize=12, fontweight='bold')
        plt.colorbar(im, ax=ax3)
        
        # Feature values bar chart
        ax4 = fig.add_subplot(gs[1, :])
        features = list(glcm_features.keys())
        values = list(glcm_features.values())
        colors = plt.cm.Set3(np.linspace(0, 1, len(features)))
        bars = ax4.bar(features, values, color=colors, alpha=0.8, edgecolor='black')
        ax4.set_ylabel('Feature Value', fontsize=11)
        ax4.set_title('Haralick Texture Features', fontsize=12, fontweight='bold')
        ax4.tick_params(axis='x', rotation=45)
        ax4.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=9)
        
        # GLCM diagonal analysis
        ax5 = fig.add_subplot(gs[2, 0])
        diagonal = np.diag(glcm_matrix)
        ax5.plot(diagonal, linewidth=2, color='blue')
        ax5.set_xlabel('Gray Level', fontsize=10)
        ax5.set_ylabel('Co-occurrence', fontsize=10)
        ax5.set_title('GLCM Diagonal\n(Homogeneity)', fontsize=11, fontweight='bold')
        ax5.grid(True, alpha=0.3)
        
        # Feature comparison (if multiple images)
        ax6 = fig.add_subplot(gs[2, 1])
        feature_names = ['Contrast', 'Correlation', 'Energy', 'Homogeneity']
        feature_vals = [glcm_features.get(f.lower(), 0) for f in feature_names]
        ax6.bar(feature_names, feature_vals, color=['red', 'green', 'blue', 'orange'], alpha=0.7)
        ax6.set_ylabel('Value', fontsize=10)
        ax6.set_title('Key Features', fontsize=11, fontweight='bold')
        ax6.tick_params(axis='x', rotation=15)
        ax6.grid(True, alpha=0.3, axis='y')
        
        # Entropy visualization
        ax7 = fig.add_subplot(gs[2, 2])
        glcm_prob = glcm_norm
        entropy_map = -glcm_prob * np.log(glcm_prob + 1e-10)
        im = ax7.imshow(entropy_map, cmap='coolwarm')
        ax7.set_title('Entropy Map', fontsize=11, fontweight='bold')
        plt.colorbar(im, ax=ax7)
        
        plt.suptitle('GLCM Texture Feature Analysis', fontsize=16, fontweight='bold')
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close()
    
    def visualize_dimensionality_reduction(
        self,
        features_original: np.ndarray,
        features_pca: np.ndarray,
        features_tsne: np.ndarray,
        labels: np.ndarray,
        save_path: Path
    ):
        """Visualize dimensionality reduction results"""
        fig = plt.figure(figsize=(20, 12))
        gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
        
        # PCA visualization (2D)
        ax1 = fig.add_subplot(gs[0, 0])
        unique_labels = np.unique(labels)
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
        for i, label in enumerate(unique_labels):
            mask = labels == label
            ax1.scatter(features_pca[mask, 0], features_pca[mask, 1], 
                       c=[colors[i]], label=f'Class {label}', alpha=0.6, s=50)
        ax1.set_xlabel('PC1', fontsize=11)
        ax1.set_ylabel('PC2', fontsize=11)
        ax1.set_title('PCA Visualization\n(2D projection)', fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # t-SNE visualization
        ax2 = fig.add_subplot(gs[0, 1])
        for i, label in enumerate(unique_labels):
            mask = labels == label
            ax2.scatter(features_tsne[mask, 0], features_tsne[mask, 1],
                       c=[colors[i]], label=f'Class {label}', alpha=0.6, s=50)
        ax2.set_xlabel('t-SNE 1', fontsize=11)
        ax2.set_ylabel('t-SNE 2', fontsize=11)
        ax2.set_title('t-SNE Visualization\n(2D embedding)', fontsize=12, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Variance explained (PCA)
        ax3 = fig.add_subplot(gs[0, 2])
        pca_model = PCA()
        pca_model.fit(features_original)
        cumsum_variance = np.cumsum(pca_model.explained_variance_ratio_)
        n_components_95 = np.argmax(cumsum_variance >= 0.95) + 1
        ax3.plot(cumsum_variance[:100], linewidth=2, color='blue')
        ax3.axhline(0.95, color='red', linestyle='--', label='95% Variance')
        ax3.axvline(n_components_95, color='red', linestyle='--', alpha=0.5)
        ax3.set_xlabel('Number of Components', fontsize=10)
        ax3.set_ylabel('Cumulative Variance', fontsize=10)
        ax3.set_title(f'PCA Variance Explained\n({n_components_95} components for 95%)', 
                     fontsize=11, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Feature space comparison
        ax4 = fig.add_subplot(gs[1, :])
        dimensions = ['Original', 'PCA', 't-SNE']
        dims = [features_original.shape[1], features_pca.shape[1], features_tsne.shape[1]]
        colors_bar = ['blue', 'green', 'orange']
        bars = ax4.bar(dimensions, dims, color=colors_bar, alpha=0.7, edgecolor='black')
        ax4.set_ylabel('Dimensions', fontsize=11)
        ax4.set_title('Dimensionality Comparison', fontsize=12, fontweight='bold')
        ax4.grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for bar, dim in zip(bars, dims):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{dim}', ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        plt.suptitle('Dimensionality Reduction Analysis', fontsize=16, fontweight='bold')
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close()
    
    def create_comprehensive_module2_report(
        self,
        images: List[np.ndarray],
        feature_results: Dict,
        save_dir: Path
    ):
        """Create comprehensive Module 2 report"""
        module2_dir = save_dir / "module2_comprehensive"
        module2_dir.mkdir(parents=True, exist_ok=True)
        
        # Process first image for detailed visualizations
        if len(images) == 0:
            print("Warning: No images provided for visualization")
            return
        
        sample_img = images[0]
        
        # SIFT
        if 'sift' in feature_results and feature_results['sift'] is not None:
            try:
                self.visualize_sift_keypoints(
                    sample_img,
                    feature_results['sift'].get('keypoints', []),
                    feature_results['sift'].get('descriptors', None),
                    module2_dir / "sift_analysis.png"
                )
            except Exception as e:
                print(f"Warning: SIFT visualization failed: {e}")
        
        # SURF
        if 'surf' in feature_results and feature_results['surf'] is not None:
            try:
                self.visualize_surf_keypoints(
                    sample_img,
                    feature_results['surf'].get('keypoints', []),
                    feature_results['surf'].get('descriptors', None),
                    module2_dir / "surf_analysis.png"
                )
            except Exception as e:
                print(f"Warning: SURF visualization failed: {e}")
        
        # HOG
        if 'hog' in feature_results and feature_results['hog'] is not None:
            try:
                hog_features = feature_results['hog'].get('features', None)
                hog_image = feature_results['hog'].get('image', None)
                if hog_features is not None:
                    self.visualize_hog_features(
                        sample_img,
                        hog_features,
                        hog_image,
                        module2_dir / "hog_analysis.png"
                    )
            except Exception as e:
                print(f"Warning: HOG visualization failed: {e}")
        
        # LBP
        if 'lbp' in feature_results and feature_results['lbp'] is not None:
            try:
                lbp_image = feature_results['lbp'].get('image', None)
                lbp_histogram = feature_results['lbp'].get('histogram', None)
                if lbp_histogram is not None:
                    self.visualize_lbp_features(
                        sample_img,
                        lbp_image if lbp_image is not None else sample_img,
                        lbp_histogram,
                        module2_dir / "lbp_analysis.png"
                    )
            except Exception as e:
                print(f"Warning: LBP visualization failed: {e}")
        
        # GLCM
        if 'glcm' in feature_results and feature_results['glcm'] is not None:
            try:
                glcm_features = feature_results['glcm'].get('features', {})
                glcm_matrix = feature_results['glcm'].get('matrix', None)
                if glcm_matrix is not None and len(glcm_features) > 0:
                    self.visualize_glcm_features(
                        sample_img,
                        glcm_features,
                        glcm_matrix,
                        module2_dir / "glcm_analysis.png"
                    )
            except Exception as e:
                print(f"Warning: GLCM visualization failed: {e}")
        
        # Dimensionality reduction
        if ('pca' in feature_results and 'tsne' in feature_results and 
            feature_results.get('original_features') is not None):
            try:
                self.visualize_dimensionality_reduction(
                    feature_results['original_features'],
                    feature_results['pca']['features'],
                    feature_results['tsne']['features'],
                    feature_results['labels'],
                    module2_dir / "dimensionality_reduction.png"
                )
            except Exception as e:
                print(f"Warning: Dimensionality reduction visualization failed: {e}")
        
        print(f"✓ Module 2 comprehensive visualizations saved to: {module2_dir}")
