"""
Module 1: Foundations of Vision and Image Analysis
Implements preprocessing, transformations, restoration, and edge detection
"""
import cv2
import numpy as np
from typing import Tuple, List, Dict
from skimage import restoration, filters, exposure
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt
from pathlib import Path


class ImagePreprocessor:
    """Comprehensive image preprocessing pipeline"""
    
    def __init__(self, config: Dict):
        self.config = config
    
    def geometric_transform(self, img: np.ndarray, transform_type: str = 'rotation') -> np.ndarray:
        """Apply geometric transformations"""
        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        
        if transform_type == 'rotation':
            angle = np.random.uniform(*self.config['rotation_range'])
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            return cv2.warpAffine(img, M, (w, h))
        
        elif transform_type == 'affine':
            pts1 = np.float32([[0, 0], [w, 0], [0, h]])
            pts2 = pts1 + np.random.uniform(-10, 10, pts1.shape).astype(np.float32)
            M = cv2.getAffineTransform(pts1, pts2)
            return cv2.warpAffine(img, M, (w, h))
        
        elif transform_type == 'translation':
            tx, ty = np.random.uniform(-20, 20, 2)
            M = np.float32([[1, 0, tx], [0, 1, ty]])
            return cv2.warpAffine(img, M, (w, h))
        
        return img
    
    def intensity_transform(self, img: np.ndarray, transform_type: str = 'gamma') -> np.ndarray:
        """Apply intensity-based transformations"""
        if transform_type == 'gamma':
            gamma = np.random.uniform(*self.config['gamma_range'])
            return exposure.adjust_gamma(img, gamma)
        
        elif transform_type == 'clahe':
            if len(img.shape) == 3:
                lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                lab[:, :, 0] = clahe.apply(lab[:, :, 0])
                return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
            else:
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                return clahe.apply(img)
        
        elif transform_type == 'histogram_equalization':
            if len(img.shape) == 3:
                yuv = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
                yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
                return cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB)
            else:
                return cv2.equalizeHist(img)
        
        return img
    
    def add_noise(self, img: np.ndarray, noise_type: str = 'gaussian') -> Tuple[np.ndarray, np.ndarray]:
        """Add noise to image"""
        img_float = img.astype(np.float32) / 255.0
        
        if noise_type == 'gaussian':
            noise = np.random.normal(0, self.config['noise_std'], img.shape)
            noisy = np.clip(img_float + noise, 0, 1)
            return (noisy * 255).astype(np.uint8), noise
        
        elif noise_type == 'salt_pepper':
            noisy = img.copy()
            prob = 0.05
            salt = np.random.random(img.shape[:2]) < prob
            pepper = np.random.random(img.shape[:2]) < prob
            noisy[salt] = 255
            noisy[pepper] = 0
            return noisy, None
        
        elif noise_type == 'poisson':
            noisy = np.random.poisson(img_float * 255) / 255.0
            return np.clip(noisy * 255, 0, 255).astype(np.uint8), None
        
        return img, None
    
    def apply_blur(self, img: np.ndarray, blur_type: str = 'gaussian') -> np.ndarray:
        """Apply blur to image"""
        if blur_type == 'gaussian':
            kernel_size = self.config['gaussian_blur_kernel']
            sigma = self.config['gaussian_blur_sigma']
            return cv2.GaussianBlur(img, kernel_size, sigma)
        
        elif blur_type == 'motion':
            kernel_size = self.config['motion_blur_kernel_size']
            kernel = np.zeros((kernel_size, kernel_size))
            kernel[int((kernel_size-1)/2), :] = np.ones(kernel_size)
            kernel = kernel / kernel_size
            return cv2.filter2D(img, -1, kernel)
        
        elif blur_type == 'defocus':
            kernel_size = self.config['defocus_blur_kernel_size']
            return cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)
        
        elif blur_type == 'box':
            return cv2.blur(img, (5, 5))
        
        return img
    
    def denoise(self, img: np.ndarray, method: str = 'gaussian') -> np.ndarray:
        """Denoise image"""
        if method == 'gaussian':
            return cv2.GaussianBlur(img, (5, 5), 0)
        
        elif method == 'median':
            return cv2.medianBlur(img, 5)
        
        elif method == 'bilateral':
            return cv2.bilateralFilter(img, 9, 75, 75)
        
        elif method == 'wiener':
            if len(img.shape) == 3:
                result = np.zeros_like(img)
                for i in range(3):
                    result[:, :, i] = restoration.wiener(img[:, :, i].astype(float))
                return np.clip(result, 0, 255).astype(np.uint8)
            else:
                result = restoration.wiener(img.astype(float))
                return np.clip(result, 0, 255).astype(np.uint8)
        
        elif method == 'nlm':
            # Non-local means denoising
            return cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)
        
        return img
    
    def deblur(self, img: np.ndarray, method: str = 'wiener') -> np.ndarray:
        """Deblur image"""
        if method == 'wiener':
            # Simple Wiener deconvolution with a basic PSF
            psf = np.ones((5, 5)) / 25  # Simple point spread function
            balance = 0.1  # Regularization parameter
            
            if len(img.shape) == 3:
                result = np.zeros_like(img)
                for i in range(3):
                    result[:, :, i] = restoration.wiener(
                        img[:, :, i].astype(float) / 255.0, 
                        psf, 
                        balance
                    ) * 255
                return np.clip(result, 0, 255).astype(np.uint8)
            else:
                result = restoration.wiener(
                    img.astype(float) / 255.0, 
                    psf, 
                    balance
                ) * 255
                return np.clip(result, 0, 255).astype(np.uint8)
        
        elif method == 'richardson_lucy':
            # Richardson-Lucy deconvolution
            psf = np.ones((5, 5)) / 25  # Simple point spread function
            if len(img.shape) == 3:
                result = np.zeros_like(img)
                for i in range(3):
                    result[:, :, i] = restoration.richardson_lucy(
                        img[:, :, i].astype(float) / 255.0, psf, num_iter=30
                    ) * 255
                return np.clip(result, 0, 255).astype(np.uint8)
            else:
                result = restoration.richardson_lucy(
                    img.astype(float) / 255.0, psf, num_iter=30
                ) * 255
                return np.clip(result, 0, 255).astype(np.uint8)
        
        return img
    
    def extract_edges(self, img: np.ndarray, method: str = 'canny') -> np.ndarray:
        """Extract edges from image"""
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            gray = img
        
        if method == 'canny':
            low = self.config['canny_low']
            high = self.config['canny_high']
            return cv2.Canny(gray, low, high)
        
        elif method == 'sobel':
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            return np.sqrt(sobelx**2 + sobely**2).astype(np.uint8)
        
        elif method == 'laplacian':
            return cv2.Laplacian(gray, cv2.CV_64F).astype(np.uint8)
        
        elif method == 'log':
            # Laplacian of Gaussian
            return filters.laplace(filters.gaussian(gray, sigma=1.0))
        
        return gray
    
    def compute_image_statistics(self, img: np.ndarray) -> Dict:
        """Compute comprehensive image statistics"""
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            gray = img
        
        stats = {
            'mean': np.mean(gray),
            'std': np.std(gray),
            'min': np.min(gray),
            'max': np.max(gray),
            'median': np.median(gray),
            'brightness': np.mean(gray),
            'contrast': np.std(gray),
            'sharpness': np.var(cv2.Laplacian(gray, cv2.CV_64F)),
        }
        
        return stats
    
    def evaluate_restoration(
        self,
        original: np.ndarray,
        restored: np.ndarray
    ) -> Dict[str, float]:
        """Evaluate restoration quality"""
        if original.shape != restored.shape:
            restored = cv2.resize(restored, (original.shape[1], original.shape[0]))
        
        # Convert to grayscale for metrics
        if len(original.shape) == 3:
            orig_gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
            rest_gray = cv2.cvtColor(restored, cv2.COLOR_RGB2GRAY)
        else:
            orig_gray = original
            rest_gray = restored
        
        psnr_val = psnr(orig_gray, rest_gray, data_range=255)
        ssim_val = ssim(orig_gray, rest_gray, data_range=255)
        
        return {
            'PSNR': psnr_val,
            'SSIM': ssim_val
        }


def analyze_preprocessing_pipeline(
    preprocessor: ImagePreprocessor,
    blurry_img: np.ndarray,
    sharp_img: np.ndarray,
    save_dir: Path = None
) -> Dict:
    """Comprehensive preprocessing pipeline analysis"""
    results = {}
    
    # 1. Geometric transformations
    print("Applying geometric transformations...")
    rotated = preprocessor.geometric_transform(blurry_img, 'rotation')
    affine = preprocessor.geometric_transform(blurry_img, 'affine')
    
    # 2. Intensity transformations
    print("Applying intensity transformations...")
    gamma_corrected = preprocessor.intensity_transform(blurry_img, 'gamma')
    clahe_img = preprocessor.intensity_transform(blurry_img, 'clahe')
    
    # 3. Noise addition and denoising
    print("Adding noise and denoising...")
    noisy_img, _ = preprocessor.add_noise(blurry_img, 'gaussian')
    denoised_gaussian = preprocessor.denoise(noisy_img, 'gaussian')
    denoised_median = preprocessor.denoise(noisy_img, 'median')
    denoised_bilateral = preprocessor.denoise(noisy_img, 'bilateral')
    
    # 4. Deblurring
    print("Deblurring...")
    deblurred_wiener = preprocessor.deblur(blurry_img, 'wiener')
    deblurred_rl = preprocessor.deblur(blurry_img, 'richardson_lucy')
    
    # 5. Edge detection
    print("Extracting edges...")
    edges_canny = preprocessor.extract_edges(blurry_img, 'canny')
    edges_sobel = preprocessor.extract_edges(blurry_img, 'sobel')
    edges_laplacian = preprocessor.extract_edges(blurry_img, 'laplacian')
    
    # 6. Evaluate restoration
    print("Evaluating restoration...")
    wiener_metrics = preprocessor.evaluate_restoration(sharp_img, deblurred_wiener)
    rl_metrics = preprocessor.evaluate_restoration(sharp_img, deblurred_rl)
    
    results = {
        'geometric': {
            'rotated': rotated,
            'affine': affine
        },
        'intensity': {
            'gamma': gamma_corrected,
            'clahe': clahe_img
        },
        'denoising': {
            'noisy': noisy_img,
            'gaussian': denoised_gaussian,
            'median': denoised_median,
            'bilateral': denoised_bilateral
        },
        'deblurring': {
            'wiener': deblurred_wiener,
            'richardson_lucy': deblurred_rl
        },
        'edges': {
            'canny': edges_canny,
            'sobel': edges_sobel,
            'laplacian': edges_laplacian
        },
        'metrics': {
            'wiener': wiener_metrics,
            'richardson_lucy': rl_metrics
        }
    }
    
    # Visualize results
    if save_dir:
        visualize_preprocessing_results(blurry_img, sharp_img, results, save_dir)
    
    return results


def visualize_preprocessing_results(
    blurry_img: np.ndarray,
    sharp_img: np.ndarray,
    results: Dict,
    save_dir: Path
):
    """Visualize preprocessing results"""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Create comprehensive visualization
    fig, axes = plt.subplots(4, 4, figsize=(16, 16))
    axes = axes.flatten()
    
    images = [
        ('Original Blurry', blurry_img),
        ('Original Sharp', sharp_img),
        ('Rotated', results['geometric']['rotated']),
        ('Affine', results['geometric']['affine']),
        ('Gamma Corrected', results['intensity']['gamma']),
        ('CLAHE', results['intensity']['clahe']),
        ('Noisy', results['denoising']['noisy']),
        ('Gaussian Denoised', results['denoising']['gaussian']),
        ('Median Denoised', results['denoising']['median']),
        ('Bilateral Denoised', results['denoising']['bilateral']),
        ('Wiener Deblurred', results['deblurring']['wiener']),
        ('RL Deblurred', results['deblurring']['richardson_lucy']),
        ('Canny Edges', results['edges']['canny']),
        ('Sobel Edges', results['edges']['sobel']),
        ('Laplacian Edges', results['edges']['laplacian']),
        ('', None)
    ]
    
    for idx, (title, img) in enumerate(images):
        if img is not None:
            ax = axes[idx]
            if len(img.shape) == 2 or (len(img.shape) == 3 and img.shape[2] == 1):
                ax.imshow(img, cmap='gray')
            else:
                ax.imshow(img)
            ax.set_title(title)
            ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_dir / 'preprocessing_results.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # Save metrics
    metrics_file = save_dir / 'restoration_metrics.txt'
    with open(metrics_file, 'w') as f:
        f.write("Restoration Metrics:\n")
        f.write("=" * 50 + "\n")
        f.write(f"Wiener Deconvolution:\n")
        for key, val in results['metrics']['wiener'].items():
            f.write(f"  {key}: {val:.4f}\n")
        f.write(f"\nRichardson-Lucy:\n")
        for key, val in results['metrics']['richardson_lucy'].items():
            f.write(f"  {key}: {val:.4f}\n")

