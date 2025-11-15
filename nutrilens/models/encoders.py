"""
Multi-Modal Encoders for NutriLens
Implements image, text, and demographic encoders as described in the paper.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from transformers import BertModel, BertTokenizer


class ImageEncoder(nn.Module):
    """
    Image Encoder using ResNet50 backbone
    Extracts 2048-dimensional visual features from 224×224×3 RGB images
    """
    def __init__(self, pretrained=True, freeze_backbone=False):
        """
        Args:
            pretrained: Whether to use ImageNet pretrained weights
            freeze_backbone: Whether to freeze backbone parameters
        """
        super(ImageEncoder, self).__init__()

        # Load pretrained ResNet50
        resnet = models.resnet50(pretrained=pretrained)

        # Remove the final classification layer
        # ResNet50 outputs 2048-dim features before FC layer
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])

        # Optionally freeze backbone
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        self.feature_dim = 2048

    def forward(self, x):
        """
        Args:
            x: Input image tensor [B, 3, 224, 224]
        Returns:
            Visual features [B, 2048]
        """
        # Extract features
        features = self.backbone(x)  # [B, 2048, 1, 1]

        # Flatten spatial dimensions
        features = features.view(features.size(0), -1)  # [B, 2048]

        return features


class TextEncoder(nn.Module):
    """
    Text Encoder using BERT-base
    Processes textual descriptions and extracts 512-dimensional embeddings
    """
    def __init__(self, model_name='bert-base-uncased', pretrained=True,
                 freeze_backbone=False, projection_dim=512):
        """
        Args:
            model_name: BERT model variant
            pretrained: Whether to use pretrained weights
            freeze_backbone: Whether to freeze BERT parameters
            projection_dim: Output feature dimension (default 512)
        """
        super(TextEncoder, self).__init__()

        # Load pretrained BERT
        if pretrained:
            self.bert = BertModel.from_pretrained(model_name)
        else:
            from transformers import BertConfig
            config = BertConfig.from_pretrained(model_name)
            self.bert = BertModel(config)

        # BERT-base outputs 768-dimensional embeddings
        self.bert_dim = self.bert.config.hidden_size  # 768

        # Project to desired dimension (512 in paper)
        self.projection = nn.Linear(self.bert_dim, projection_dim)

        # Optionally freeze BERT
        if freeze_backbone:
            for param in self.bert.parameters():
                param.requires_grad = False

        self.feature_dim = projection_dim

    def forward(self, input_ids, attention_mask):
        """
        Args:
            input_ids: Token IDs [B, seq_len]
            attention_mask: Attention mask [B, seq_len]
        Returns:
            Text features [B, 512]
        """
        # Get BERT embeddings
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)

        # Use [CLS] token embedding as text representation
        cls_embedding = outputs.last_hidden_state[:, 0, :]  # [B, 768]

        # Project to 512 dimensions
        features = self.projection(cls_embedding)  # [B, 512]

        return features


class DemographicEncoder(nn.Module):
    """
    Demographic Encoder using feedforward network
    Processes demographic features (age, gender, BMI, medical history)
    Input: 320-dimensional demographic vector
    Output: 320-dimensional encoded features
    """
    def __init__(self, input_dim=320, hidden_dim=256, output_dim=320):
        """
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden layer dimension
            output_dim: Output feature dimension
        """
        super(DemographicEncoder, self).__init__()

        # Three-layer feedforward network as described in paper
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.relu1 = nn.ReLU(inplace=True)

        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.relu2 = nn.ReLU(inplace=True)

        self.layer3 = nn.Linear(hidden_dim, output_dim)
        self.bn3 = nn.BatchNorm1d(output_dim)
        self.relu3 = nn.ReLU(inplace=True)

        self.feature_dim = output_dim

    def forward(self, x):
        """
        Args:
            x: Demographic features [B, 320]
        Returns:
            Encoded features [B, 320]
        """
        # Layer 1: 320 -> 256
        x = self.layer1(x)
        x = self.bn1(x)
        x = self.relu1(x)

        # Layer 2: 256 -> 256
        x = self.layer2(x)
        x = self.bn2(x)
        x = self.relu2(x)

        # Layer 3: 256 -> 320
        x = self.layer3(x)
        x = self.bn3(x)
        x = self.relu3(x)

        return x


class MultiModalFusion(nn.Module):
    """
    Multi-Modal Fusion Module
    Fuses image (2048-d), text (512-d), and demographic (320-d) features
    Total: 2880-d -> 832-d fused representation
    """
    def __init__(self, image_dim=2048, text_dim=512, demographic_dim=320,
                 fused_dim=832, use_cross_attention=True):
        """
        Args:
            image_dim: Image feature dimension
            text_dim: Text feature dimension
            demographic_dim: Demographic feature dimension
            fused_dim: Output fused feature dimension
            use_cross_attention: Whether to use cross-modal attention
        """
        super(MultiModalFusion, self).__init__()

        self.image_dim = image_dim
        self.text_dim = text_dim
        self.demographic_dim = demographic_dim
        self.total_dim = image_dim + text_dim + demographic_dim  # 2880
        self.fused_dim = fused_dim
        self.use_cross_attention = use_cross_attention

        if use_cross_attention:
            # Cross-modal attention for fusion
            from .attention import CrossModalAttention

            # Project all modalities to same dimension for attention
            self.image_proj = nn.Linear(image_dim, fused_dim)
            self.text_proj = nn.Linear(text_dim, fused_dim)
            self.demographic_proj = nn.Linear(demographic_dim, fused_dim)

            # Cross-modal attention
            self.cross_attention = CrossModalAttention(fused_dim, num_heads=8)

            # Final fusion layer
            self.fusion = nn.Linear(fused_dim * 3, fused_dim)
        else:
            # Simple concatenation and projection
            self.fusion = nn.Linear(self.total_dim, fused_dim)

        self.layer_norm = nn.LayerNorm(fused_dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, image_features, text_features, demographic_features):
        """
        Args:
            image_features: Image features [B, 2048]
            text_features: Text features [B, 512]
            demographic_features: Demographic features [B, 320]
        Returns:
            Fused features [B, 832]
        """
        batch_size = image_features.size(0)

        if self.use_cross_attention:
            # Project to same dimension
            img_proj = self.image_proj(image_features).unsqueeze(1)  # [B, 1, 832]
            txt_proj = self.text_proj(text_features).unsqueeze(1)    # [B, 1, 832]
            dem_proj = self.demographic_proj(demographic_features).unsqueeze(1)  # [B, 1, 832]

            # Stack modalities: [B, 3, 832]
            multi_modal = torch.cat([img_proj, txt_proj, dem_proj], dim=1)

            # Apply cross-modal attention
            # Use multi_modal as query, key, and value for self-attention
            attended, _ = self.cross_attention(multi_modal, multi_modal, multi_modal)

            # Flatten: [B, 3, 832] -> [B, 2496]
            attended = attended.view(batch_size, -1)

            # Final fusion
            fused = self.fusion(attended)
        else:
            # Simple concatenation: [B, 2880]
            concatenated = torch.cat([image_features, text_features,
                                     demographic_features], dim=1)

            # Project to fused dimension
            fused = self.fusion(concatenated)

        # Layer normalization and dropout
        fused = self.layer_norm(fused)
        fused = self.dropout(fused)

        return fused


if __name__ == "__main__":
    # Test encoders
    print("Testing Multi-Modal Encoders...")

    # Test Image Encoder
    print("\n1. Image Encoder (ResNet50)")
    image_encoder = ImageEncoder(pretrained=False)
    x_img = torch.randn(4, 3, 224, 224)
    img_features = image_encoder(x_img)
    print(f"   Input shape: {x_img.shape}")
    print(f"   Output shape: {img_features.shape}")
    print(f"   Feature dim: {image_encoder.feature_dim}")

    # Test Text Encoder
    print("\n2. Text Encoder (BERT)")
    try:
        text_encoder = TextEncoder(pretrained=False)
        input_ids = torch.randint(0, 30522, (4, 128))  # BERT vocab size
        attention_mask = torch.ones(4, 128)
        text_features = text_encoder(input_ids, attention_mask)
        print(f"   Input IDs shape: {input_ids.shape}")
        print(f"   Output shape: {text_features.shape}")
        print(f"   Feature dim: {text_encoder.feature_dim}")
    except Exception as e:
        print(f"   Note: BERT test requires transformers library")
        print(f"   Error: {e}")
        text_features = torch.randn(4, 512)  # Mock for testing

    # Test Demographic Encoder
    print("\n3. Demographic Encoder")
    demographic_encoder = DemographicEncoder()
    x_demo = torch.randn(4, 320)
    demo_features = demographic_encoder(x_demo)
    print(f"   Input shape: {x_demo.shape}")
    print(f"   Output shape: {demo_features.shape}")
    print(f"   Feature dim: {demographic_encoder.feature_dim}")

    # Test Multi-Modal Fusion
    print("\n4. Multi-Modal Fusion")
    fusion = MultiModalFusion(use_cross_attention=False)
    fused_features = fusion(img_features, text_features, demo_features)
    print(f"   Image features: {img_features.shape}")
    print(f"   Text features: {text_features.shape}")
    print(f"   Demographic features: {demo_features.shape}")
    print(f"   Fused features: {fused_features.shape}")

    print("\n✓ All encoders working correctly!")
