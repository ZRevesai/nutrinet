"""
Attention Mechanisms for NutriLens
Implements channel, spatial, and cross-modal attention as described in the paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ChannelAttention(nn.Module):
    """
    Channel Attention Module
    Implements Equation (4) from the paper:
    A_c(F) = σ(W_2(ReLU(W_1(GAP(F)))))
    """
    def __init__(self, in_channels, reduction_ratio=4):
        """
        Args:
            in_channels: Number of input channels (C)
            reduction_ratio: Channel reduction ratio (r), default=4
        """
        super(ChannelAttention, self).__init__()
        self.in_channels = in_channels
        self.reduction_ratio = reduction_ratio

        # Global Average Pooling
        self.gap = nn.AdaptiveAvgPool2d(1)

        # Two-layer MLP with reduction
        self.fc1 = nn.Linear(in_channels, in_channels // reduction_ratio, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(in_channels // reduction_ratio, in_channels, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        Args:
            x: Input feature map [B, C, H, W]
        Returns:
            Attention-weighted feature map [B, C, H, W]
        """
        batch_size, channels, height, width = x.size()

        # Global average pooling: [B, C, H, W] -> [B, C, 1, 1]
        gap = self.gap(x)

        # Flatten: [B, C, 1, 1] -> [B, C]
        gap = gap.view(batch_size, channels)

        # Two-layer MLP with squeeze-and-excitation
        attention = self.fc1(gap)
        attention = self.relu(attention)
        attention = self.fc2(attention)
        attention = self.sigmoid(attention)

        # Reshape for broadcasting: [B, C] -> [B, C, 1, 1]
        attention = attention.view(batch_size, channels, 1, 1)

        # Apply attention weights
        return x * attention


class SpatialAttention(nn.Module):
    """
    Spatial Attention Module
    Implements Equation (6) from the paper:
    A_s(F) = σ(Conv([AvgPool(F); MaxPool(F)]))
    """
    def __init__(self, kernel_size=7):
        """
        Args:
            kernel_size: Convolution kernel size, default=7
        """
        super(SpatialAttention, self).__init__()
        assert kernel_size in [3, 7], "Kernel size must be 3 or 7"

        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size,
                             padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        Args:
            x: Input feature map [B, C, H, W]
        Returns:
            Attention-weighted feature map [B, C, H, W]
        """
        # Average pooling along channel dimension: [B, C, H, W] -> [B, 1, H, W]
        avg_pool = torch.mean(x, dim=1, keepdim=True)

        # Max pooling along channel dimension: [B, C, H, W] -> [B, 1, H, W]
        max_pool, _ = torch.max(x, dim=1, keepdim=True)

        # Concatenate pooled features: [B, 2, H, W]
        pooled = torch.cat([avg_pool, max_pool], dim=1)

        # Apply convolution and sigmoid
        attention = self.conv(pooled)
        attention = self.sigmoid(attention)

        # Apply spatial attention weights
        return x * attention


class CrossModalAttention(nn.Module):
    """
    Cross-Modal Attention Module
    Implements Equation (5) from the paper:
    Attention(Q, K, V) = softmax(QK^T/√d_k)V
    """
    def __init__(self, embed_dim, num_heads=8, dropout=0.1):
        """
        Args:
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            dropout: Dropout probability
        """
        super(CrossModalAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        assert embed_dim % num_heads == 0, "Embed dim must be divisible by num_heads"

        # Query, Key, Value projections
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)

        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

        self.scale = math.sqrt(self.head_dim)

    def forward(self, query, key, value, mask=None):
        """
        Args:
            query: Query tensor [B, N_q, D]
            key: Key tensor [B, N_k, D]
            value: Value tensor [B, N_v, D]
            mask: Optional attention mask [B, N_q, N_k]
        Returns:
            Attention output [B, N_q, D] and attention weights [B, H, N_q, N_k]
        """
        batch_size = query.size(0)

        # Project to Q, K, V
        Q = self.q_proj(query)  # [B, N_q, D]
        K = self.k_proj(key)    # [B, N_k, D]
        V = self.v_proj(value)  # [B, N_v, D]

        # Reshape for multi-head attention: [B, N, D] -> [B, H, N, D/H]
        Q = Q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention: QK^T/√d_k
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale  # [B, H, N_q, N_k]

        # Apply mask if provided
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        # Softmax normalization
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        # Apply attention to values
        attention_output = torch.matmul(attention_weights, V)  # [B, H, N_q, D/H]

        # Concatenate heads: [B, H, N_q, D/H] -> [B, N_q, D]
        attention_output = attention_output.transpose(1, 2).contiguous()
        attention_output = attention_output.view(batch_size, -1, self.embed_dim)

        # Final projection
        output = self.out_proj(attention_output)

        return output, attention_weights


class NutritionAwareAttention(nn.Module):
    """
    Combined Nutrition-Aware Attention Module
    Integrates channel and spatial attention sequentially (CBAM-style)
    """
    def __init__(self, in_channels, reduction_ratio=4, spatial_kernel_size=7):
        """
        Args:
            in_channels: Number of input channels
            reduction_ratio: Channel attention reduction ratio
            spatial_kernel_size: Spatial attention kernel size
        """
        super(NutritionAwareAttention, self).__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_attention = SpatialAttention(spatial_kernel_size)

    def forward(self, x):
        """
        Args:
            x: Input feature map [B, C, H, W]
        Returns:
            Attention-weighted feature map [B, C, H, W]
        """
        # Apply channel attention first
        x = self.channel_attention(x)

        # Then apply spatial attention
        x = self.spatial_attention(x)

        return x


class AttentionGuidedConv(nn.Module):
    """
    Attention-Guided Convolution Block
    Combines convolution with nutrition-aware attention
    """
    def __init__(self, in_channels, out_channels, kernel_size=3,
                 stride=1, padding=1, use_attention=True):
        """
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            kernel_size: Convolution kernel size
            stride: Convolution stride
            padding: Convolution padding
            use_attention: Whether to use attention mechanism
        """
        super(AttentionGuidedConv, self).__init__()
        self.use_attention = use_attention

        # Convolution layer
        self.conv = nn.Conv2d(in_channels, out_channels,
                             kernel_size=kernel_size,
                             stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        # Attention module
        if use_attention:
            self.attention = NutritionAwareAttention(out_channels)

    def forward(self, x):
        """
        Args:
            x: Input feature map [B, C_in, H, W]
        Returns:
            Output feature map [B, C_out, H', W']
        """
        # Apply convolution, batch norm, and activation
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)

        # Apply attention if enabled
        if self.use_attention:
            x = self.attention(x)

        return x


if __name__ == "__main__":
    # Test attention mechanisms
    print("Testing Attention Mechanisms...")

    # Test Channel Attention
    print("\n1. Channel Attention")
    x = torch.randn(2, 64, 28, 28)
    channel_attn = ChannelAttention(64)
    out = channel_attn(x)
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {out.shape}")

    # Test Spatial Attention
    print("\n2. Spatial Attention")
    spatial_attn = SpatialAttention(kernel_size=7)
    out = spatial_attn(x)
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {out.shape}")

    # Test Cross-Modal Attention
    print("\n3. Cross-Modal Attention")
    query = torch.randn(2, 10, 512)
    key = torch.randn(2, 20, 512)
    value = torch.randn(2, 20, 512)
    cross_attn = CrossModalAttention(512, num_heads=8)
    out, weights = cross_attn(query, key, value)
    print(f"   Query shape: {query.shape}")
    print(f"   Key shape: {key.shape}")
    print(f"   Value shape: {value.shape}")
    print(f"   Output shape: {out.shape}")
    print(f"   Attention weights shape: {weights.shape}")

    # Test Nutrition-Aware Attention
    print("\n4. Nutrition-Aware Attention")
    nutrition_attn = NutritionAwareAttention(64)
    out = nutrition_attn(x)
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {out.shape}")

    # Test Attention-Guided Conv
    print("\n5. Attention-Guided Convolution")
    attn_conv = AttentionGuidedConv(64, 128)
    out = attn_conv(x)
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {out.shape}")

    print("\n✓ All attention mechanisms working correctly!")
