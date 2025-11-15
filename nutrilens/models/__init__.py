"""NutriLens Model Components"""

from .nutrilens import NutriLens
from .attention import (
    ChannelAttention,
    SpatialAttention,
    CrossModalAttention,
    NutritionAwareAttention,
    AttentionGuidedConv
)
from .encoders import (
    ImageEncoder,
    TextEncoder,
    DemographicEncoder,
    MultiModalFusion
)
from .losses import (
    NutriLensLoss,
    NutrientPredictionLoss,
    DeficiencyClassificationLoss,
    SparsityLoss,
    ConsistencyLoss
)

__all__ = [
    'NutriLens',
    'ChannelAttention',
    'SpatialAttention',
    'CrossModalAttention',
    'NutritionAwareAttention',
    'AttentionGuidedConv',
    'ImageEncoder',
    'TextEncoder',
    'DemographicEncoder',
    'MultiModalFusion',
    'NutriLensLoss',
    'NutrientPredictionLoss',
    'DeficiencyClassificationLoss',
    'SparsityLoss',
    'ConsistencyLoss'
]
