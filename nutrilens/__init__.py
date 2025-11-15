"""
NutriLens: Interpretable Nutrition Assessment System
"""

__version__ = "1.0.0"
__author__ = "NutriLens Team"
__description__ = "Attention-guided encoder-decoder architecture for interpretable nutritional assessment"

from .models.nutrilens import NutriLens
from .models.losses import NutriLensLoss
from .models.attention import (
    ChannelAttention,
    SpatialAttention,
    CrossModalAttention,
    NutritionAwareAttention
)
from .models.encoders import (
    ImageEncoder,
    TextEncoder,
    DemographicEncoder,
    MultiModalFusion
)

__all__ = [
    'NutriLens',
    'NutriLensLoss',
    'ChannelAttention',
    'SpatialAttention',
    'CrossModalAttention',
    'NutritionAwareAttention',
    'ImageEncoder',
    'TextEncoder',
    'DemographicEncoder',
    'MultiModalFusion'
]
