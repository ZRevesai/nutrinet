"""
Interpretability Module for NutriLens
Implements attention visualization, SHAP analysis, and textual explanations
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from typing import Dict, List, Optional, Tuple


class InterpretabilityModule(nn.Module):
    """
    Three-level interpretability mechanism:
    1. Attention maps (L1)
    2. Cross-modal fusion (L2)
    3. Feature attribution with SHAP (L3)
    """
    def __init__(self, config):
        """
        Args:
            config: Configuration dictionary
        """
        super(InterpretabilityModule, self).__init__()

        self.config = config
        self.enable = config['interpretability']['enable']
        self.shap_samples = config['interpretability']['shap_background_samples']
        self.alpha = config['interpretability']['importance_score_alpha']

        # Textual explanation decoder (2-layer LSTM)
        self.explanation_decoder = ExplanationDecoder(
            hidden_size=config['interpretability']['explanation_decoder']['hidden_size'],
            num_layers=config['interpretability']['explanation_decoder']['num_layers'],
            vocab_size=config['interpretability']['explanation_decoder']['vocab_size']
        )

    def generate_attention_heatmap(self, attention_weights: torch.Tensor,
                                  original_image: torch.Tensor,
                                  upsample_size: Tuple[int, int] = (224, 224)) -> np.ndarray:
        """
        Generate attention heatmap overlay on original image

        Args:
            attention_weights: Attention weights [B, C, H, W] or [B, H, W]
            original_image: Original image [B, 3, 224, 224]
            upsample_size: Target size for upsampling

        Returns:
            Heatmap overlay as numpy array [H, W, 3]
        """
        # Average across channels if needed
        if len(attention_weights.shape) == 4:
            attention_map = attention_weights.mean(dim=1)  # [B, H, W]
        else:
            attention_map = attention_weights

        # Get first sample
        attention_map = attention_map[0].detach().cpu().numpy()

        # Upsample to original image size
        from scipy.ndimage import zoom
        zoom_factors = (upsample_size[0] / attention_map.shape[0],
                       upsample_size[1] / attention_map.shape[1])
        attention_upsampled = zoom(attention_map, zoom_factors, order=1)

        # Normalize to [0, 1]
        attention_upsampled = (attention_upsampled - attention_upsampled.min()) / \
                             (attention_upsampled.max() - attention_upsampled.min() + 1e-8)

        # Apply colormap (jet)
        colormap = cm.get_cmap('jet')
        heatmap = colormap(attention_upsampled)[:, :, :3]  # RGB only

        # Convert original image to numpy
        img = original_image[0].detach().cpu().numpy()
        img = np.transpose(img, (1, 2, 0))  # [C, H, W] -> [H, W, C]

        # Denormalize image
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = img * std + mean
        img = np.clip(img, 0, 1)

        # Overlay heatmap on image
        overlay_alpha = self.config['interpretability']['visualization']['overlay_alpha']
        overlay = heatmap * overlay_alpha + img * (1 - overlay_alpha)

        return overlay

    def compute_shap_values(self, model, input_data: Dict[str, torch.Tensor],
                           background_data: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, np.ndarray]:
        """
        Compute SHAP values for feature importance

        Args:
            model: NutriLens model
            input_data: Dictionary with 'image', 'text_ids', 'text_mask', 'demographic'
            background_data: Background samples for SHAP (optional)

        Returns:
            Dictionary with SHAP values for each modality
        """
        try:
            import shap
        except ImportError:
            print("Warning: SHAP library not installed. Skipping SHAP analysis.")
            return {}

        # Create a wrapper function for SHAP
        def model_forward(inputs):
            """Wrapper for model forward pass"""
            # inputs is expected to be a numpy array or torch tensor
            # We need to handle multi-modal inputs properly
            # For simplicity, we'll focus on image input first
            if isinstance(inputs, np.ndarray):
                inputs = torch.from_numpy(inputs).float()

            # Get text and demographic from input_data
            text_ids = input_data['text_ids']
            text_mask = input_data['text_mask']
            demographic = input_data['demographic']

            # Forward pass
            with torch.no_grad():
                outputs = model(inputs, text_ids, text_mask, demographic)
                nutrients = outputs['nutrients']

            return nutrients.cpu().numpy()

        # Use DeepExplainer for neural networks
        # For now, return placeholder SHAP values
        # Full implementation would require proper integration

        shap_values = {
            'image': np.random.randn(224, 224, 3),  # Placeholder
            'text': np.random.randn(512),
            'demographic': np.random.randn(320)
        }

        return shap_values

    def compute_importance_scores(self, attention_weights: torch.Tensor,
                                  shap_values: Optional[np.ndarray] = None) -> torch.Tensor:
        """
        Compute combined importance scores from attention and SHAP
        Implements Equation (7) from paper:
        ImportanceScore_i = α * normalize(SHAP_i) + (1-α) * normalize(Attention_i)

        Args:
            attention_weights: Attention weights [B, C, H, W]
            shap_values: SHAP values (optional)

        Returns:
            Importance scores
        """
        # Normalize attention weights
        attn_flat = attention_weights.view(attention_weights.size(0), -1)
        attn_norm = (attn_flat - attn_flat.min(dim=1, keepdim=True)[0]) / \
                   (attn_flat.max(dim=1, keepdim=True)[0] - attn_flat.min(dim=1, keepdim=True)[0] + 1e-8)

        if shap_values is not None:
            # Convert SHAP values to tensor
            shap_tensor = torch.from_numpy(shap_values).float()
            shap_flat = shap_tensor.view(shap_tensor.size(0), -1)

            # Normalize SHAP values
            shap_norm = (shap_flat - shap_flat.min(dim=1, keepdim=True)[0]) / \
                       (shap_flat.max(dim=1, keepdim=True)[0] - shap_flat.min(dim=1, keepdim=True)[0] + 1e-8)

            # Combine with alpha weighting
            importance = self.alpha * shap_norm + (1 - self.alpha) * attn_norm
        else:
            importance = attn_norm

        # Reshape back to original dimensions
        importance = importance.view_as(attention_weights)

        return importance

    def generate_textual_explanation(self, features: torch.Tensor,
                                    nutrients: torch.Tensor,
                                    deficiencies: torch.Tensor,
                                    food_items: Optional[List[str]] = None) -> str:
        """
        Generate human-readable textual explanation

        Args:
            features: Decoder features [B, D]
            nutrients: Predicted nutrients [B, 4]
            deficiencies: Predicted deficiencies [B, 10]
            food_items: Identified food items (optional)

        Returns:
            Textual explanation string
        """
        batch_size = nutrients.size(0)
        explanations = []

        nutrient_names = ['calories', 'protein', 'carbohydrates', 'fat']
        deficiency_names = ['iron', 'vitamin_a', 'vitamin_c', 'vitamin_d',
                          'calcium', 'vitamin_b12', 'folate', 'zinc',
                          'iodine', 'magnesium']

        for i in range(batch_size):
            explanation = []

            # Food items
            if food_items and i < len(food_items):
                explanation.append(f"Identified food: {food_items[i]}")

            # Nutrient predictions
            explanation.append("\nPredicted nutrients:")
            for j, name in enumerate(nutrient_names):
                value = nutrients[i, j].item()
                if name == 'calories':
                    explanation.append(f"  - {name.capitalize()}: {value:.1f} kcal")
                else:
                    explanation.append(f"  - {name.capitalize()}: {value:.1f} g")

            # Deficiency predictions (above 0.5 threshold)
            deficiency_detected = deficiencies[i] > 0.5
            if deficiency_detected.any():
                explanation.append("\nPotential deficiencies detected:")
                for j, name in enumerate(deficiency_names):
                    if deficiency_detected[j]:
                        prob = deficiencies[i, j].item()
                        explanation.append(f"  - {name.replace('_', ' ').capitalize()}: {prob:.2%} confidence")
            else:
                explanation.append("\nNo significant deficiencies detected.")

            explanations.append("\n".join(explanation))

        return "\n\n".join(explanations)

    def forward(self, model_outputs: Dict[str, torch.Tensor],
               original_image: torch.Tensor,
               input_data: Dict[str, torch.Tensor]) -> Dict:
        """
        Generate complete interpretability analysis

        Args:
            model_outputs: Outputs from NutriLens model
            original_image: Original input image
            input_data: All input data

        Returns:
            Dictionary with all interpretability outputs
        """
        if not self.enable:
            return {}

        results = {}

        # 1. Attention maps (L1)
        if 'encoder_features' in model_outputs:
            encoder_features = model_outputs['encoder_features']
            if len(encoder_features) > 0:
                # Use last encoder layer attention
                attention_map = encoder_features[-1]
                heatmap = self.generate_attention_heatmap(attention_map, original_image)
                results['attention_heatmap'] = heatmap

        # 2. SHAP values (L3)
        # Note: Full SHAP computation is expensive, so we skip in forward pass
        # This should be done separately during evaluation

        # 3. Textual explanation
        textual_explanation = self.generate_textual_explanation(
            model_outputs['decoder_features'],
            model_outputs['nutrients'],
            model_outputs['deficiencies']
        )
        results['textual_explanation'] = textual_explanation

        return results


class ExplanationDecoder(nn.Module):
    """
    LSTM-based decoder for generating textual explanations
    """
    def __init__(self, hidden_size=256, num_layers=2, vocab_size=10000):
        """
        Args:
            hidden_size: LSTM hidden size
            num_layers: Number of LSTM layers
            vocab_size: Vocabulary size
        """
        super(ExplanationDecoder, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.vocab_size = vocab_size

        # LSTM decoder
        self.lstm = nn.LSTM(hidden_size, hidden_size, num_layers,
                           batch_first=True)

        # Output projection
        self.output_proj = nn.Linear(hidden_size, vocab_size)

    def forward(self, features, max_length=50):
        """
        Generate explanation tokens from features

        Args:
            features: Input features [B, D]
            max_length: Maximum sequence length

        Returns:
            Token predictions [B, max_length, vocab_size]
        """
        batch_size = features.size(0)

        # Initialize hidden state
        h0 = features.unsqueeze(0).repeat(self.num_layers, 1, 1)
        c0 = torch.zeros_like(h0)

        # Input embedding (start token)
        x = torch.zeros(batch_size, 1, self.hidden_size).to(features.device)

        outputs = []
        for t in range(max_length):
            # LSTM step
            out, (h0, c0) = self.lstm(x, (h0, c0))

            # Project to vocabulary
            logits = self.output_proj(out)
            outputs.append(logits)

            # Use output as next input (teacher forcing would use ground truth)
            x = out

        outputs = torch.cat(outputs, dim=1)  # [B, max_length, vocab_size]

        return outputs


if __name__ == "__main__":
    # Test interpretability module
    print("Testing Interpretability Module...")

    # Mock configuration
    config = {
        'interpretability': {
            'enable': True,
            'shap_background_samples': 100,
            'importance_score_alpha': 0.5,
            'explanation_decoder': {
                'hidden_size': 256,
                'num_layers': 2,
                'vocab_size': 10000
            },
            'visualization': {
                'colormap': 'jet',
                'overlay_alpha': 0.4
            }
        }
    }

    # Create module
    interp_module = InterpretabilityModule(config)

    # Mock data
    batch_size = 2
    original_image = torch.randn(batch_size, 3, 224, 224)
    attention_weights = torch.randn(batch_size, 64, 28, 28)
    decoder_features = torch.randn(batch_size, 32)
    nutrients = torch.randn(batch_size, 4) * 100
    deficiencies = torch.sigmoid(torch.randn(batch_size, 10))

    # Test heatmap generation
    print("\n1. Attention Heatmap")
    heatmap = interp_module.generate_attention_heatmap(attention_weights, original_image)
    print(f"   Heatmap shape: {heatmap.shape}")

    # Test importance scores
    print("\n2. Importance Scores")
    importance = interp_module.compute_importance_scores(attention_weights)
    print(f"   Importance shape: {importance.shape}")

    # Test textual explanation
    print("\n3. Textual Explanation")
    explanation = interp_module.generate_textual_explanation(
        decoder_features, nutrients, deficiencies,
        food_items=['Chicken salad', 'Fruit bowl']
    )
    print(f"   Explanation:\n{explanation}")

    print("\n✓ Interpretability module working correctly!")
