"""
Loss Functions for NutriLens Training
Implements composite loss function from Equation (8) in the paper
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class NutriLensLoss(nn.Module):
    """
    Composite loss function for NutriLens training

    Implements Equation (8) from paper:
    L_total = αL_nutrient + βL_deficiency + γ*(L_sparse + L_consist)

    where:
    - L_nutrient: MSE for continuous nutrient values (Equation 9)
    - L_deficiency: Binary cross-entropy for deficiency classification (Equation 10)
    - L_sparse: L1 regularization on attention weights (Equation 11)
    - L_consist: Consistency between attention and SHAP attributions (Equation 12)
    """

    def __init__(self, config):
        """
        Args:
            config: Configuration dictionary with loss weights
        """
        super(NutriLensLoss, self).__init__()

        # Loss weights (α, β, γ from paper)
        self.alpha = config['training']['loss_weights']['nutrient']  # 0.4
        self.beta = config['training']['loss_weights']['deficiency']  # 0.3
        self.gamma = config['training']['loss_weights']['interpretability']  # 0.3

        # Regularization coefficients
        self.lambda_s = config['training']['regularization']['sparsity_lambda']  # 0.1
        self.lambda_c = config['training']['regularization']['consistency_lambda']  # 0.3

        # Component loss functions
        self.nutrient_loss_fn = NutrientPredictionLoss()
        self.deficiency_loss_fn = DeficiencyClassificationLoss()
        self.sparsity_loss_fn = SparsityLoss(self.lambda_s)
        self.consistency_loss_fn = ConsistencyLoss(self.lambda_c)

    def forward(self, predictions, targets, attention_weights=None, shap_values=None):
        """
        Compute total loss

        Args:
            predictions: Dictionary with 'nutrients' and 'deficiencies'
            targets: Dictionary with ground truth 'nutrients' and 'deficiencies'
            attention_weights: List of attention maps (optional)
            shap_values: SHAP attribution values (optional)

        Returns:
            Dictionary with total loss and individual components
        """
        # L_nutrient: MSE for continuous nutrient values
        nutrient_loss = self.nutrient_loss_fn(
            predictions['nutrients'],
            targets['nutrients']
        )

        # L_deficiency: Binary cross-entropy for deficiency classification
        deficiency_loss = self.deficiency_loss_fn(
            predictions['deficiencies'],
            targets['deficiencies']
        )

        # L_sparse: L1 regularization on attention weights
        if attention_weights is not None and len(attention_weights) > 0:
            sparsity_loss = self.sparsity_loss_fn(attention_weights)
        else:
            sparsity_loss = torch.tensor(0.0).to(predictions['nutrients'].device)

        # L_consist: Consistency between attention and SHAP
        if attention_weights is not None and shap_values is not None:
            consistency_loss = self.consistency_loss_fn(attention_weights, shap_values)
        else:
            consistency_loss = torch.tensor(0.0).to(predictions['nutrients'].device)

        # Total loss: L_total = αL_nutrient + βL_deficiency + γ*(L_sparse + L_consist)
        total_loss = (
            self.alpha * nutrient_loss +
            self.beta * deficiency_loss +
            self.gamma * (sparsity_loss + consistency_loss)
        )

        return {
            'total': total_loss,
            'nutrient': nutrient_loss,
            'deficiency': deficiency_loss,
            'sparsity': sparsity_loss,
            'consistency': consistency_loss
        }


class NutrientPredictionLoss(nn.Module):
    """
    Nutrient Prediction Loss (Equation 9)
    L_nutrient = (1/N) Σ_{i=1}^N (y_i - ŷ_i)^2

    Mean Squared Error for continuous nutrient values:
    - Calories (kcal)
    - Protein (g)
    - Carbohydrates (g)
    - Fat (g)
    """

    def __init__(self):
        super(NutrientPredictionLoss, self).__init__()
        self.mse = nn.MSELoss()

    def forward(self, predictions, targets):
        """
        Args:
            predictions: Predicted nutrient values [B, 4]
            targets: Ground truth nutrient values [B, 4]

        Returns:
            MSE loss
        """
        return self.mse(predictions, targets)


class DeficiencyClassificationLoss(nn.Module):
    """
    Deficiency Classification Loss (Equation 10)
    L_deficiency = -(1/M) Σ_{j=1}^M [d_j*log(p_j) + (1-d_j)*log(1-p_j)]

    Binary Cross-Entropy for multi-label deficiency classification
    """

    def __init__(self):
        super(DeficiencyClassificationLoss, self).__init__()
        self.bce = nn.BCELoss()

    def forward(self, predictions, targets):
        """
        Args:
            predictions: Predicted deficiency probabilities [B, M]
            targets: Ground truth deficiency labels [B, M]

        Returns:
            BCE loss
        """
        return self.bce(predictions, targets)


class SparsityLoss(nn.Module):
    """
    Sparsity Loss (Equation 11)
    L_sparse = λ_s * Σ||A||_1

    L1 regularization on attention weights to encourage focused attention
    """

    def __init__(self, lambda_s=0.1):
        """
        Args:
            lambda_s: Sparsity regularization coefficient
        """
        super(SparsityLoss, self).__init__()
        self.lambda_s = lambda_s

    def forward(self, attention_weights):
        """
        Args:
            attention_weights: List of attention maps [B, C, H, W]

        Returns:
            L1 sparsity loss
        """
        total_l1 = 0.0

        for attn in attention_weights:
            total_l1 += torch.abs(attn).sum()

        # Average over number of attention maps and batch size
        if len(attention_weights) > 0:
            num_elements = sum(a.numel() for a in attention_weights)
            sparsity_loss = self.lambda_s * (total_l1 / num_elements)
        else:
            sparsity_loss = torch.tensor(0.0)

        return sparsity_loss


class ConsistencyLoss(nn.Module):
    """
    Consistency Loss (Equation 12)
    L_consist = λ_c * Σ(normalize(SHAP) - normalize(A))^2

    Alignment between attention maps and SHAP attributions
    """

    def __init__(self, lambda_c=0.3):
        """
        Args:
            lambda_c: Consistency regularization coefficient
        """
        super(ConsistencyLoss, self).__init__()
        self.lambda_c = lambda_c

    def normalize(self, x):
        """
        Normalize tensor to [0, 1] range

        Args:
            x: Input tensor

        Returns:
            Normalized tensor
        """
        x_flat = x.view(x.size(0), -1)
        x_min = x_flat.min(dim=1, keepdim=True)[0]
        x_max = x_flat.max(dim=1, keepdim=True)[0]
        x_norm = (x_flat - x_min) / (x_max - x_min + 1e-8)
        return x_norm.view_as(x)

    def forward(self, attention_weights, shap_values):
        """
        Args:
            attention_weights: List of attention maps [B, C, H, W]
            shap_values: SHAP attribution values (same shape as attention)

        Returns:
            Consistency loss
        """
        if not isinstance(shap_values, torch.Tensor):
            # Convert numpy to tensor if needed
            import numpy as np
            if isinstance(shap_values, np.ndarray):
                shap_values = torch.from_numpy(shap_values).float()
            else:
                return torch.tensor(0.0)

        total_consistency = 0.0
        count = 0

        for attn in attention_weights:
            # Normalize both attention and SHAP
            attn_norm = self.normalize(attn)

            # Match SHAP dimensions with attention if needed
            if shap_values.shape != attn.shape:
                # Resize SHAP to match attention
                shap_resized = F.interpolate(
                    shap_values.unsqueeze(1) if len(shap_values.shape) == 3 else shap_values,
                    size=attn.shape[-2:],
                    mode='bilinear',
                    align_corners=False
                )
                shap_norm = self.normalize(shap_resized)
            else:
                shap_norm = self.normalize(shap_values)

            # Compute MSE between normalized values
            total_consistency += F.mse_loss(attn_norm, shap_norm)
            count += 1

        if count > 0:
            consistency_loss = self.lambda_c * (total_consistency / count)
        else:
            consistency_loss = torch.tensor(0.0)

        return consistency_loss


class WeightedMSELoss(nn.Module):
    """
    Weighted MSE Loss for handling different nutrient scales
    Useful when nutrients have different magnitudes (e.g., calories vs protein)
    """

    def __init__(self, weights=None):
        """
        Args:
            weights: Tensor of shape [4] with weights for each nutrient
                    Default: [1.0, 10.0, 10.0, 10.0] (calories, protein, carbs, fat)
        """
        super(WeightedMSELoss, self).__init__()

        if weights is None:
            # Default weights: calories have lower weight due to larger magnitude
            self.register_buffer('weights', torch.tensor([1.0, 10.0, 10.0, 10.0]))
        else:
            self.register_buffer('weights', torch.tensor(weights))

    def forward(self, predictions, targets):
        """
        Args:
            predictions: Predicted nutrient values [B, 4]
            targets: Ground truth nutrient values [B, 4]

        Returns:
            Weighted MSE loss
        """
        squared_errors = (predictions - targets) ** 2
        weighted_errors = squared_errors * self.weights.unsqueeze(0)
        return weighted_errors.mean()


if __name__ == "__main__":
    # Test loss functions
    print("Testing Loss Functions...")

    # Mock configuration
    config = {
        'training': {
            'loss_weights': {
                'nutrient': 0.4,
                'deficiency': 0.3,
                'interpretability': 0.3
            },
            'regularization': {
                'sparsity_lambda': 0.1,
                'consistency_lambda': 0.3
            }
        }
    }

    # Create loss module
    loss_module = NutriLensLoss(config)

    # Mock predictions and targets
    batch_size = 4
    predictions = {
        'nutrients': torch.randn(batch_size, 4) * 100,
        'deficiencies': torch.sigmoid(torch.randn(batch_size, 10))
    }

    targets = {
        'nutrients': torch.randn(batch_size, 4) * 100,
        'deficiencies': torch.randint(0, 2, (batch_size, 10)).float()
    }

    # Mock attention weights
    attention_weights = [
        torch.randn(batch_size, 32, 28, 28),
        torch.randn(batch_size, 64, 14, 14)
    ]

    # Compute loss
    losses = loss_module(predictions, targets, attention_weights)

    print("\nLoss Components:")
    for key, value in losses.items():
        print(f"  {key}: {value.item():.4f}")

    # Test individual losses
    print("\n1. Nutrient Loss (MSE)")
    nutrient_loss_fn = NutrientPredictionLoss()
    nutrient_loss = nutrient_loss_fn(predictions['nutrients'], targets['nutrients'])
    print(f"   Loss: {nutrient_loss.item():.4f}")

    print("\n2. Deficiency Loss (BCE)")
    deficiency_loss_fn = DeficiencyClassificationLoss()
    deficiency_loss = deficiency_loss_fn(predictions['deficiencies'], targets['deficiencies'])
    print(f"   Loss: {deficiency_loss.item():.4f}")

    print("\n3. Sparsity Loss (L1)")
    sparsity_loss_fn = SparsityLoss(lambda_s=0.1)
    sparsity_loss = sparsity_loss_fn(attention_weights)
    print(f"   Loss: {sparsity_loss.item():.4f}")

    print("\n4. Weighted MSE Loss")
    weighted_mse_fn = WeightedMSELoss()
    weighted_loss = weighted_mse_fn(predictions['nutrients'], targets['nutrients'])
    print(f"   Loss: {weighted_loss.item():.4f}")

    print("\n✓ All loss functions working correctly!")
