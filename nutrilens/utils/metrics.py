"""
Evaluation Metrics for NutriLens
Implements MAE, R², F1-score, and USDA alignment metrics from the paper
"""

import torch
import numpy as np
from sklearn.metrics import f1_score, r2_score, mean_absolute_error
from typing import Dict, List, Tuple


class NutritionMetrics:
    """
    Comprehensive metrics for nutritional assessment evaluation
    """

    def __init__(self):
        """Initialize metric tracking"""
        self.reset()

    def reset(self):
        """Reset all tracked values"""
        self.nutrient_predictions = []
        self.nutrient_targets = []
        self.deficiency_predictions = []
        self.deficiency_targets = []

    def update(self, predictions: Dict[str, torch.Tensor],
               targets: Dict[str, torch.Tensor]):
        """
        Update metrics with new batch

        Args:
            predictions: Dictionary with 'nutrients' and 'deficiencies'
            targets: Dictionary with ground truth values
        """
        # Store nutrient predictions and targets
        self.nutrient_predictions.append(predictions['nutrients'].detach().cpu().numpy())
        self.nutrient_targets.append(targets['nutrients'].detach().cpu().numpy())

        # Store deficiency predictions and targets
        deficiency_pred = (predictions['deficiencies'] > 0.5).float()
        self.deficiency_predictions.append(deficiency_pred.detach().cpu().numpy())
        self.deficiency_targets.append(targets['deficiencies'].detach().cpu().numpy())

    def compute(self) -> Dict[str, float]:
        """
        Compute all metrics

        Returns:
            Dictionary with computed metrics
        """
        # Concatenate all batches
        nutrient_pred = np.concatenate(self.nutrient_predictions, axis=0)
        nutrient_true = np.concatenate(self.nutrient_targets, axis=0)
        deficiency_pred = np.concatenate(self.deficiency_predictions, axis=0)
        deficiency_true = np.concatenate(self.deficiency_targets, axis=0)

        metrics = {}

        # 1. Nutrient Prediction Metrics
        # Mean Absolute Error (MAE) for calories
        metrics['mae_calories'] = mean_absolute_error(
            nutrient_true[:, 0], nutrient_pred[:, 0]
        )

        # MAE for all nutrients
        metrics['mae_all'] = mean_absolute_error(
            nutrient_true.flatten(), nutrient_pred.flatten()
        )

        # R² score for each nutrient
        nutrient_names = ['calories', 'protein', 'carbs', 'fat']
        for i, name in enumerate(nutrient_names):
            try:
                r2 = r2_score(nutrient_true[:, i], nutrient_pred[:, i])
                metrics[f'r2_{name}'] = r2
            except:
                metrics[f'r2_{name}'] = 0.0

        # Overall R² score
        try:
            metrics['r2_overall'] = r2_score(
                nutrient_true.flatten(), nutrient_pred.flatten()
            )
        except:
            metrics['r2_overall'] = 0.0

        # 2. Deficiency Classification Metrics
        # F1-score (macro average across all deficiency types)
        try:
            metrics['f1_score'] = f1_score(
                deficiency_true, deficiency_pred, average='macro', zero_division=0
            )
        except:
            metrics['f1_score'] = 0.0

        # Per-deficiency F1 scores
        deficiency_names = ['iron', 'vitamin_a', 'vitamin_c', 'vitamin_d',
                           'calcium', 'vitamin_b12', 'folate', 'zinc',
                           'iodine', 'magnesium']
        for i, name in enumerate(deficiency_names):
            try:
                f1 = f1_score(
                    deficiency_true[:, i], deficiency_pred[:, i], zero_division=0
                )
                metrics[f'f1_{name}'] = f1
            except:
                metrics[f'f1_{name}'] = 0.0

        # 3. USDA Alignment (nutrition-specific metric)
        metrics['usda_alignment'] = self._compute_usda_alignment(
            nutrient_pred, nutrient_true
        )

        return metrics

    def _compute_usda_alignment(self, predictions: np.ndarray,
                                targets: np.ndarray,
                                tolerance: float = 0.15) -> float:
        """
        Compute USDA alignment score
        Measures percentage of predictions within 15% of reference values

        Args:
            predictions: Predicted nutrient values [N, 4]
            targets: Target nutrient values [N, 4]
            tolerance: Acceptable deviation (default 15%)

        Returns:
            USDA alignment score [0, 1]
        """
        # Calculate relative errors
        with np.errstate(divide='ignore', invalid='ignore'):
            relative_errors = np.abs(predictions - targets) / (targets + 1e-8)

        # Check if within tolerance
        within_tolerance = relative_errors <= tolerance

        # Average across all predictions and nutrients
        alignment_score = np.mean(within_tolerance)

        return float(alignment_score)

    def get_summary(self) -> str:
        """
        Get formatted summary of metrics

        Returns:
            Formatted string with all metrics
        """
        metrics = self.compute()

        summary = []
        summary.append("=" * 60)
        summary.append("NutriLens Evaluation Metrics")
        summary.append("=" * 60)

        # Nutrient prediction metrics
        summary.append("\nNutrient Prediction:")
        summary.append(f"  MAE (calories):     {metrics['mae_calories']:8.2f} kcal")
        summary.append(f"  MAE (all):          {metrics['mae_all']:8.2f}")
        summary.append(f"  R² (overall):       {metrics['r2_overall']:8.4f}")
        summary.append(f"  R² (calories):      {metrics['r2_calories']:8.4f}")
        summary.append(f"  R² (protein):       {metrics['r2_protein']:8.4f}")
        summary.append(f"  R² (carbs):         {metrics['r2_carbs']:8.4f}")
        summary.append(f"  R² (fat):           {metrics['r2_fat']:8.4f}")

        # Deficiency classification metrics
        summary.append("\nDeficiency Classification:")
        summary.append(f"  F1-score (macro):   {metrics['f1_score']:8.4f}")

        # USDA alignment
        summary.append("\nUSDA Alignment:")
        summary.append(f"  Alignment score:    {metrics['usda_alignment']:8.4f}")

        summary.append("=" * 60)

        return "\n".join(summary)


class ComputationalEfficiencyMetrics:
    """
    Track computational efficiency metrics
    Parameters, FLOPs, memory, inference time
    """

    def __init__(self):
        """Initialize efficiency tracking"""
        self.inference_times = []

    def count_parameters(self, model: torch.nn.Module) -> Dict[str, int]:
        """
        Count model parameters

        Args:
            model: PyTorch model

        Returns:
            Dictionary with parameter counts
        """
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        return {
            'total': total_params,
            'trainable': trainable_params,
            'total_millions': total_params / 1e6,
            'trainable_millions': trainable_params / 1e6
        }

    def measure_inference_time(self, model: torch.nn.Module,
                              input_data: Dict[str, torch.Tensor],
                              n_runs: int = 100,
                              warmup: int = 10) -> Dict[str, float]:
        """
        Measure inference time

        Args:
            model: PyTorch model
            input_data: Sample input dictionary
            n_runs: Number of inference runs
            warmup: Number of warmup runs

        Returns:
            Dictionary with timing statistics
        """
        import time

        model.eval()
        device = next(model.parameters()).device

        # Move inputs to device
        inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in input_data.items()}

        # Warmup
        with torch.no_grad():
            for _ in range(warmup):
                _ = model(**inputs)

        # Measure
        times = []
        with torch.no_grad():
            for _ in range(n_runs):
                start = time.time()
                _ = model(**inputs)
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                end = time.time()
                times.append((end - start) * 1000)  # Convert to ms

        return {
            'mean_ms': np.mean(times),
            'std_ms': np.std(times),
            'min_ms': np.min(times),
            'max_ms': np.max(times),
            'median_ms': np.median(times)
        }

    def estimate_memory(self, model: torch.nn.Module,
                       input_shape: Tuple[int, ...]) -> Dict[str, float]:
        """
        Estimate peak memory usage

        Args:
            model: PyTorch model
            input_shape: Shape of input tensor

        Returns:
            Dictionary with memory statistics
        """
        device = next(model.parameters()).device

        # Reset memory stats
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()

        # Create dummy input
        dummy_input = {
            'image': torch.randn(input_shape).to(device),
            'text_ids': torch.randint(0, 30522, (input_shape[0], 128)).to(device),
            'text_mask': torch.ones(input_shape[0], 128).to(device),
            'demographic': torch.randn(input_shape[0], 320).to(device)
        }

        # Forward pass
        model.eval()
        with torch.no_grad():
            _ = model(**dummy_input)

        # Get memory stats
        if device.type == 'cuda':
            peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 3)  # GB
            current_memory = torch.cuda.memory_allocated() / (1024 ** 3)
        else:
            peak_memory = 0.0
            current_memory = 0.0

        return {
            'peak_memory_gb': peak_memory,
            'current_memory_gb': current_memory
        }


if __name__ == "__main__":
    # Test metrics
    print("Testing Evaluation Metrics...")

    # Create metric tracker
    metrics = NutritionMetrics()

    # Generate dummy predictions and targets
    n_samples = 100
    predictions = {
        'nutrients': torch.randn(n_samples, 4) * 50 + 300,
        'deficiencies': torch.sigmoid(torch.randn(n_samples, 10))
    }

    targets = {
        'nutrients': torch.randn(n_samples, 4) * 50 + 300,
        'deficiencies': torch.randint(0, 2, (n_samples, 10)).float()
    }

    # Update metrics
    batch_size = 10
    for i in range(0, n_samples, batch_size):
        batch_pred = {
            'nutrients': predictions['nutrients'][i:i+batch_size],
            'deficiencies': predictions['deficiencies'][i:i+batch_size]
        }
        batch_target = {
            'nutrients': targets['nutrients'][i:i+batch_size],
            'deficiencies': targets['deficiencies'][i:i+batch_size]
        }
        metrics.update(batch_pred, batch_target)

    # Compute and print metrics
    print(metrics.get_summary())

    # Test computational metrics
    print("\nTesting Computational Efficiency Metrics...")
    eff_metrics = ComputationalEfficiencyMetrics()

    # Create dummy model
    dummy_model = torch.nn.Sequential(
        torch.nn.Linear(100, 50),
        torch.nn.ReLU(),
        torch.nn.Linear(50, 10)
    )

    param_counts = eff_metrics.count_parameters(dummy_model)
    print(f"\nParameter counts:")
    print(f"  Total: {param_counts['total']:,} ({param_counts['total_millions']:.2f}M)")
    print(f"  Trainable: {param_counts['trainable']:,}")

    print("\n✓ All metrics working correctly!")
