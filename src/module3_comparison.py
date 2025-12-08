"""
Module 3: Comparative Analysis
Compare deep learning (Module 3) vs classical features (Module 2)
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report
)
import json
import pandas as pd


class ModuleComparison:
    """Compare Module 2 (classical) vs Module 3 (deep learning)"""
    
    def __init__(self):
        self.module2_results = {}
        self.module3_results = {}
        self.comparison_metrics = {}
    
    def load_module2_results(self, results_path: Path):
        """Load Module 2 results"""
        with open(results_path, 'r') as f:
            self.module2_results = json.load(f)
    
    def set_module3_results(self, results: Dict):
        """Set Module 3 results"""
        self.module3_results = results
    
    def compare_classification(
        self,
        module2_predictions: np.ndarray,
        module2_labels: np.ndarray,
        module3_predictions: np.ndarray,
        module3_labels: np.ndarray,
        class_names: List[str]
    ) -> Dict:
        """Compare classification performance"""
        # Module 2 metrics
        m2_acc = accuracy_score(module2_labels, module2_predictions)
        m2_precision, m2_recall, m2_f1, _ = precision_recall_fscore_support(
            module2_labels, module2_predictions, average='weighted', zero_division=0
        )
        m2_cm = confusion_matrix(module2_labels, module2_predictions)
        
        # Module 3 metrics
        m3_acc = accuracy_score(module3_labels, module3_predictions)
        m3_precision, m3_recall, m3_f1, _ = precision_recall_fscore_support(
            module3_labels, module3_predictions, average='weighted', zero_division=0
        )
        m3_cm = confusion_matrix(module3_labels, module3_predictions)
        
        comparison = {
            'module2': {
                'accuracy': float(m2_acc),
                'precision': float(m2_precision),
                'recall': float(m2_recall),
                'f1_score': float(m2_f1),
                'confusion_matrix': m2_cm.tolist()
            },
            'module3': {
                'accuracy': float(m3_acc),
                'precision': float(m3_precision),
                'recall': float(m3_recall),
                'f1_score': float(m3_f1),
                'confusion_matrix': m3_cm.tolist()
            },
            'improvement': {
                'accuracy': float(m3_acc - m2_acc),
                'precision': float(m3_precision - m2_precision),
                'recall': float(m3_recall - m2_recall),
                'f1_score': float(m3_f1 - m2_f1)
            },
            'relative_improvement': {
                'accuracy': float((m3_acc - m2_acc) / m2_acc * 100) if m2_acc > 0 else 0,
                'precision': float((m3_precision - m2_precision) / m2_precision * 100) if m2_precision > 0 else 0,
                'recall': float((m3_recall - m2_recall) / m2_recall * 100) if m2_recall > 0 else 0,
                'f1_score': float((m3_f1 - m2_f1) / m2_f1 * 100) if m2_f1 > 0 else 0
            }
        }
        
        self.comparison_metrics = comparison
        return comparison
    
    def visualize_comparison(
        self,
        save_dir: Path,
        class_names: List[str] = None
    ):
        """Create comprehensive comparison visualizations"""
        if not self.comparison_metrics:
            raise ValueError("No comparison metrics available. Run compare_classification first.")
        
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. Metrics comparison bar chart
        self._plot_metrics_comparison(save_dir / 'metrics_comparison.png')
        
        # 2. Confusion matrices side by side
        if class_names:
            self._plot_confusion_matrices(
                save_dir / 'confusion_matrices.png',
                class_names
            )
        
        # 3. Improvement visualization
        self._plot_improvement(save_dir / 'improvement_analysis.png')
        
        # 4. Feature space comparison (if available)
        if 'module2_features' in self.module2_results and 'module3_features' in self.module3_results:
            self._plot_feature_comparison(save_dir / 'feature_space_comparison.png')
    
    def _plot_metrics_comparison(self, save_path: Path):
        """Plot metrics comparison"""
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        m2_values = [self.comparison_metrics['module2'][m] for m in metrics]
        m3_values = [self.comparison_metrics['module3'][m] for m in metrics]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(10, 6))
        bars1 = ax.bar(x - width/2, m2_values, width, label='Module 2 (Classical)', alpha=0.8)
        bars2 = ax.bar(x + width/2, m3_values, width, label='Module 3 (Deep Learning)', alpha=0.8)
        
        ax.set_ylabel('Score')
        ax.set_title('Module 2 vs Module 3: Classification Performance')
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace('_', ' ').title() for m in metrics])
        ax.legend()
        ax.set_ylim([0, 1.1])
        
        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}',
                       ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    def _plot_confusion_matrices(
        self,
        save_path: Path,
        class_names: List[str]
    ):
        """Plot confusion matrices side by side"""
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        m2_cm = np.array(self.comparison_metrics['module2']['confusion_matrix'])
        m3_cm = np.array(self.comparison_metrics['module3']['confusion_matrix'])
        
        # Module 2 CM
        sns.heatmap(
            m2_cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            ax=axes[0],
            xticklabels=class_names,
            yticklabels=class_names
        )
        axes[0].set_title('Module 2: Classical Features')
        axes[0].set_xlabel('Predicted')
        axes[0].set_ylabel('Actual')
        
        # Module 3 CM
        sns.heatmap(
            m3_cm,
            annot=True,
            fmt='d',
            cmap='Greens',
            ax=axes[1],
            xticklabels=class_names,
            yticklabels=class_names
        )
        axes[1].set_title('Module 3: Deep Learning')
        axes[1].set_xlabel('Predicted')
        axes[1].set_ylabel('Actual')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    def _plot_improvement(self, save_path: Path):
        """Plot improvement analysis"""
        improvement = self.comparison_metrics['improvement']
        relative_improvement = self.comparison_metrics['relative_improvement']
        
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        abs_improvements = [improvement[m] for m in metrics]
        rel_improvements = [relative_improvement[m] for m in metrics]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Absolute improvement
        colors = ['green' if x > 0 else 'red' for x in abs_improvements]
        ax1.barh(metrics, abs_improvements, color=colors, alpha=0.7)
        ax1.axvline(x=0, color='black', linestyle='--', linewidth=1)
        ax1.set_xlabel('Absolute Improvement')
        ax1.set_title('Absolute Performance Improvement\n(Module 3 - Module 2)')
        ax1.grid(axis='x', alpha=0.3)
        
        # Relative improvement
        colors = ['green' if x > 0 else 'red' for x in rel_improvements]
        ax2.barh(metrics, rel_improvements, color=colors, alpha=0.7)
        ax2.axvline(x=0, color='black', linestyle='--', linewidth=1)
        ax2.set_xlabel('Relative Improvement (%)')
        ax2.set_title('Relative Performance Improvement\n((M3 - M2) / M2 × 100%)')
        ax2.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    def _plot_feature_comparison(self, save_path: Path):
        """Compare feature spaces"""
        # This would require feature vectors from both modules
        # Placeholder for feature space visualization
        pass
    
    def generate_comparison_report(
        self,
        save_path: Path
    ) -> str:
        """Generate text comparison report"""
        if not self.comparison_metrics:
            raise ValueError("No comparison metrics available.")
        
        report = []
        report.append("=" * 80)
        report.append("MODULE 2 vs MODULE 3: COMPARATIVE ANALYSIS")
        report.append("=" * 80)
        report.append("")
        
        report.append("1. CLASSIFICATION PERFORMANCE METRICS")
        report.append("-" * 80)
        report.append("")
        
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        report.append(f"{'Metric':<20} {'Module 2':<15} {'Module 3':<15} {'Improvement':<15}")
        report.append("-" * 80)
        
        for metric in metrics:
            m2_val = self.comparison_metrics['module2'][metric]
            m3_val = self.comparison_metrics['module3'][metric]
            improvement = self.comparison_metrics['improvement'][metric]
            report.append(
                f"{metric.replace('_', ' ').title():<20} "
                f"{m2_val:<15.4f} {m3_val:<15.4f} {improvement:+.4f}"
            )
        
        report.append("")
        report.append("2. RELATIVE IMPROVEMENT")
        report.append("-" * 80)
        for metric in metrics:
            rel_imp = self.comparison_metrics['relative_improvement'][metric]
            report.append(f"{metric.replace('_', ' ').title()}: {rel_imp:+.2f}%")
        
        report.append("")
        report.append("3. KEY FINDINGS")
        report.append("-" * 80)
        
        # Find best improvements
        best_metric = max(
            metrics,
            key=lambda m: self.comparison_metrics['improvement'][m]
        )
        best_improvement = self.comparison_metrics['improvement'][best_metric]
        
        report.append(f"• Best improvement: {best_metric.replace('_', ' ').title()} ({best_improvement:+.4f})")
        report.append(f"• Overall accuracy improvement: {self.comparison_metrics['improvement']['accuracy']:+.4f}")
        report.append(f"• Deep learning shows {'superior' if best_improvement > 0 else 'comparable'} performance")
        
        report_text = "\n".join(report)
        
        with open(save_path, 'w') as f:
            f.write(report_text)
        
        return report_text
