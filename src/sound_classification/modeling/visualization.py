# -*- coding: utf-8 -*-
"""
Training visualization and performance analysis.

@author: SEVENDI ELDRIGE RIFKI POLUAN
"""

import matplotlib.pyplot as plt
import numpy as np
import os


class TrainingVisualizer:
    """Generate training performance visualizations."""
    
    def __init__(self, output_dir="./model/figures"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def plot_training_metrics(self, history, epochs, best_epoch=None, best_accuracy=None):
        """
        Generate training metrics plots.
        
        Args:
            history: dict with 'accuracy', 'loss', 'mse' keys containing lists of values per epoch
            epochs: total number of epochs
            best_epoch: epoch number with best accuracy (1-indexed)
            best_accuracy: best accuracy value
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Training Performance Analysis', fontsize=16, fontweight='bold')
        
        epoch_range = np.arange(1, len(history['accuracy']) + 1)
        
        # Plot 1: Accuracy over epochs
        ax = axes[0, 0]
        ax.plot(epoch_range, history['accuracy'], 'b-', linewidth=2, label='Training Accuracy')
        if best_epoch and best_accuracy:
            ax.plot(best_epoch, best_accuracy, 'r*', markersize=15, label=f'Best (Epoch {best_epoch}: {best_accuracy:.2%})')
        ax.set_xlabel('Epoch', fontsize=11)
        ax.set_ylabel('Accuracy', fontsize=11)
        ax.set_title('Accuracy per Epoch', fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_ylim(0, 1)
        
        # Plot 2: Loss over epochs
        ax = axes[0, 1]
        ax.plot(epoch_range, history['loss'], 'g-', linewidth=2)
        ax.set_xlabel('Epoch', fontsize=11)
        ax.set_ylabel('Loss', fontsize=11)
        ax.set_title('Loss per Epoch', fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Plot 3: MSE over epochs
        ax = axes[1, 0]
        ax.plot(epoch_range, history['mse'], 'orange', linewidth=2)
        ax.set_xlabel('Epoch', fontsize=11)
        ax.set_ylabel('MSE', fontsize=11)
        ax.set_title('Mean Squared Error per Epoch', fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Plot 4: Summary stats
        ax = axes[1, 1]
        ax.axis('off')
        stats_text = f"""
Training Summary:
━━━━━━━━━━━━━━━━━━━━━━
Total Epochs:        {len(history['accuracy'])}
Final Accuracy:      {history['accuracy'][-1]:.2%}
Final Loss:          {history['loss'][-1]:.4f}

Best Performance:
━━━━━━━━━━━━━━━━━━━━━━
Best Accuracy:       {max(history['accuracy']):.2%}
Best Epoch:          {np.argmax(history['accuracy']) + 1}
Initial Accuracy:    {history['accuracy'][0]:.2%}
Improvement:         {(max(history['accuracy']) - history['accuracy'][0]):.2%}

Final Metrics:
━━━━━━━━━━━━━━━━━━━━━━
Final MSE:           {history['mse'][-1]:.4f}
Lowest Loss:         {min(history['loss']):.4f}
        """
        ax.text(0.1, 0.5, stats_text, fontsize=10, family='monospace',
                verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, "training_metrics.png")
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return output_path
    
    def plot_accuracy_curve(self, history, best_epoch=None, best_accuracy=None):
        """Generate detailed accuracy curve."""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        epoch_range = np.arange(1, len(history['accuracy']) + 1)
        ax.plot(epoch_range, history['accuracy'], 'b-', linewidth=2.5, label='Accuracy')
        
        if best_epoch and best_accuracy:
            ax.plot(best_epoch, best_accuracy, 'r*', markersize=20, 
                   label=f'Best: {best_accuracy:.2%} @ Epoch {best_epoch}')
            ax.axhline(y=best_accuracy, color='r', linestyle='--', alpha=0.3)
            ax.axvline(x=best_epoch, color='r', linestyle='--', alpha=0.3)
        
        ax.fill_between(epoch_range, 0, history['accuracy'], alpha=0.2)
        ax.set_xlabel('Epoch', fontsize=12, fontweight='bold')
        ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
        ax.set_title('Model Accuracy Progression', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=11, loc='lower right')
        ax.set_ylim([0, 1])
        
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, "accuracy_curve.png")
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return output_path
    
    def plot_loss_curve(self, history):
        """Generate detailed loss curve."""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        epoch_range = np.arange(1, len(history['loss']) + 1)
        ax.plot(epoch_range, history['loss'], 'g-', linewidth=2.5)
        ax.fill_between(epoch_range, 0, history['loss'], alpha=0.2, color='green')
        
        min_loss_epoch = np.argmin(history['loss']) + 1
        min_loss = min(history['loss'])
        ax.plot(min_loss_epoch, min_loss, 'r*', markersize=20, 
               label=f'Lowest Loss: {min_loss:.4f} @ Epoch {min_loss_epoch}')
        ax.axhline(y=min_loss, color='r', linestyle='--', alpha=0.3)
        
        ax.set_xlabel('Epoch', fontsize=12, fontweight='bold')
        ax.set_ylabel('Loss', fontsize=12, fontweight='bold')
        ax.set_title('Model Loss Progression', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=11)
        
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, "loss_curve.png")
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return output_path
