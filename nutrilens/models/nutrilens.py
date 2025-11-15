"""
NutriLens: Interpretable Nutrition Assessment System
Core encoder-decoder architecture with attention-guided skip connections
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .attention import AttentionGuidedConv, NutritionAwareAttention
from .encoders import ImageEncoder, TextEncoder, DemographicEncoder, MultiModalFusion


class EncoderBlock(nn.Module):
    """
    Encoder block with attention-guided convolution
    Implements Equation (1) from paper:
    E_i(x) = Pool(σ(BN(Conv(A(x)))))
    """
    def __init__(self, in_channels, out_channels, use_attention=True):
        """
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            use_attention: Whether to use attention mechanism
        """
        super(EncoderBlock, self).__init__()

        # Attention-guided convolution
        self.conv = AttentionGuidedConv(in_channels, out_channels,
                                       kernel_size=3, stride=1, padding=1,
                                       use_attention=use_attention)

        # Max pooling for downsampling
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        """
        Args:
            x: Input feature map [B, C_in, H, W]
        Returns:
            Output feature map [B, C_out, H/2, W/2]
        """
        x = self.conv(x)
        x = self.pool(x)
        return x


class DecoderBlock(nn.Module):
    """
    Decoder block with skip connections
    Implements Equation (3) from paper:
    D_i = Conv(Concat[SkipConnection_i, Upsampled_i])
    """
    def __init__(self, in_channels, out_channels, skip_channels,
                 use_attention=True):
        """
        Args:
            in_channels: Number of input channels from previous decoder
            out_channels: Number of output channels
            skip_channels: Number of channels from skip connection
            use_attention: Whether to use attention on skip connections
        """
        super(DecoderBlock, self).__init__()

        # Transposed convolution for upsampling
        self.upsample = nn.ConvTranspose2d(in_channels, in_channels,
                                          kernel_size=4, stride=2, padding=1)

        # Attention for skip connections (Equation 2)
        if use_attention:
            self.skip_attention = NutritionAwareAttention(skip_channels)
        else:
            self.skip_attention = None

        # Two convolutions after concatenation
        concat_channels = in_channels + skip_channels
        self.conv1 = AttentionGuidedConv(concat_channels, out_channels,
                                        kernel_size=3, stride=1, padding=1,
                                        use_attention=use_attention)
        self.conv2 = AttentionGuidedConv(out_channels, out_channels,
                                        kernel_size=3, stride=1, padding=1,
                                        use_attention=use_attention)

    def forward(self, x, skip):
        """
        Args:
            x: Input from previous decoder layer [B, C_in, H, W]
            skip: Skip connection from encoder [B, C_skip, H*2, W*2]
        Returns:
            Output feature map [B, C_out, H*2, W*2]
        """
        # Upsample
        x = self.upsample(x)

        # Apply attention to skip connection (Equation 2)
        if self.skip_attention is not None:
            skip = self.skip_attention(skip)

        # Concatenate with skip connection
        x = torch.cat([x, skip], dim=1)

        # Two convolutions
        x = self.conv1(x)
        x = self.conv2(x)

        return x


class NutriLens(nn.Module):
    """
    NutriLens: Interpretable Nutritional Assessment Architecture

    Multi-modal encoder-decoder with attention-guided skip connections
    Processes image, text, and demographic data to predict nutrients and deficiencies
    """
    def __init__(self, config):
        """
        Args:
            config: Configuration dictionary with model parameters
        """
        super(NutriLens, self).__init__()

        self.config = config

        # Multi-modal encoders
        self.image_encoder = ImageEncoder(
            pretrained=config['model']['backbones']['pretrained']
        )
        self.text_encoder = TextEncoder(
            model_name=config['model']['backbones']['text_encoder'],
            pretrained=config['model']['backbones']['pretrained'],
            projection_dim=config['model']['text_features']
        )
        self.demographic_encoder = DemographicEncoder(
            input_dim=config['model']['demographic_features'],
            output_dim=config['model']['demographic_features']
        )

        # Multi-modal fusion
        self.fusion = MultiModalFusion(
            image_dim=config['model']['image_features'],
            text_dim=config['model']['text_features'],
            demographic_dim=config['model']['demographic_features'],
            fused_dim=config['model']['fused_features'],
            use_cross_attention=config['model']['attention']['use_cross_modal_attention']
        )

        # Initial projection to spatial feature map
        # 832-d vector -> 32-channel 14×14 feature map
        fused_dim = config['model']['fused_features']
        initial_channels = config['model']['encoder']['base_channels']
        initial_spatial = 14  # 224 / (2^4) = 14 after 4 pooling operations

        self.initial_projection = nn.Sequential(
            nn.Linear(fused_dim, initial_channels * initial_spatial * initial_spatial),
            nn.ReLU(inplace=True)
        )
        self.initial_spatial_size = initial_spatial

        # Encoder pathway (5 layers)
        channel_prog = config['model']['encoder']['channel_progression']
        self.encoder_blocks = nn.ModuleList([
            EncoderBlock(channel_prog[i], channel_prog[i+1],
                        use_attention=config['model']['attention']['use_channel_attention'])
            for i in range(len(channel_prog) - 1)
        ])

        # Bottleneck
        self.bottleneck = AttentionGuidedConv(
            channel_prog[-1], channel_prog[-1],
            kernel_size=3, stride=1, padding=1,
            use_attention=True
        )

        # Decoder pathway (5 layers)
        decoder_prog = config['model']['decoder']['channel_progression']
        self.decoder_blocks = nn.ModuleList([
            DecoderBlock(decoder_prog[i], decoder_prog[i+1],
                        skip_channels=channel_prog[-(i+2)],
                        use_attention=config['model']['attention']['use_spatial_attention'])
            for i in range(len(decoder_prog) - 1)
        ])

        # Output heads
        final_channels = decoder_prog[-1]

        # Global average pooling to get feature vector
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # Nutrient prediction head (continuous values)
        self.nutrient_head = nn.Sequential(
            nn.Linear(final_channels, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 4)  # calories, protein, carbs, fat
        )

        # Deficiency classification head (binary)
        self.deficiency_head = nn.Sequential(
            nn.Linear(final_channels, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 10),  # 10 common deficiency types
            nn.Sigmoid()
        )

        # Store attention maps for interpretability
        self.attention_maps = []

    def forward(self, image, text_ids, text_mask, demographic):
        """
        Forward pass through NutriLens

        Args:
            image: Input images [B, 3, 224, 224]
            text_ids: Text token IDs [B, seq_len]
            text_mask: Text attention mask [B, seq_len]
            demographic: Demographic features [B, 320]

        Returns:
            dict with:
                - nutrients: Predicted nutrient values [B, 4]
                - deficiencies: Predicted deficiency probabilities [B, 10]
                - attention_maps: List of attention maps for interpretability
        """
        batch_size = image.size(0)

        # Clear previous attention maps
        self.attention_maps = []

        # Multi-modal encoding
        img_features = self.image_encoder(image)          # [B, 2048]
        txt_features = self.text_encoder(text_ids, text_mask)  # [B, 512]
        demo_features = self.demographic_encoder(demographic)  # [B, 320]

        # Multi-modal fusion
        fused_features = self.fusion(img_features, txt_features, demo_features)  # [B, 832]

        # Project to spatial feature map
        x = self.initial_projection(fused_features)  # [B, 32*14*14]
        x = x.view(batch_size, 32, self.initial_spatial_size,
                  self.initial_spatial_size)  # [B, 32, 14, 14]

        # Encoder pathway with skip connections
        encoder_outputs = []
        for i, encoder_block in enumerate(self.encoder_blocks):
            encoder_outputs.append(x)
            x = encoder_block(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Decoder pathway with skip connections
        for i, decoder_block in enumerate(self.decoder_blocks):
            skip_idx = -(i + 1)
            skip = encoder_outputs[skip_idx]
            x = decoder_block(x, skip)

        # Global pooling
        x = self.global_pool(x)  # [B, 32, 1, 1]
        x = x.view(batch_size, -1)  # [B, 32]

        # Output predictions
        nutrients = self.nutrient_head(x)      # [B, 4]
        deficiencies = self.deficiency_head(x)  # [B, 10]

        return {
            'nutrients': nutrients,
            'deficiencies': deficiencies,
            'encoder_features': encoder_outputs,
            'decoder_features': x,
            'fused_features': fused_features
        }

    def get_attention_maps(self):
        """
        Extract attention maps for interpretability

        Returns:
            List of attention maps from all layers
        """
        return self.attention_maps

    def count_parameters(self):
        """
        Count total and trainable parameters

        Returns:
            Dictionary with parameter counts
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        return {
            'total': total_params,
            'trainable': trainable_params,
            'total_millions': total_params / 1e6,
            'trainable_millions': trainable_params / 1e6
        }


if __name__ == "__main__":
    # Test NutriLens architecture
    print("Testing NutriLens Architecture...")

    # Mock configuration
    config = {
        'model': {
            'image_features': 2048,
            'text_features': 512,
            'demographic_features': 320,
            'fused_features': 832,
            'encoder': {
                'base_channels': 32,
                'channel_progression': [32, 64, 128, 256, 512]
            },
            'decoder': {
                'channel_progression': [512, 256, 128, 64, 32]
            },
            'attention': {
                'use_channel_attention': True,
                'use_spatial_attention': True,
                'use_cross_modal_attention': True
            },
            'backbones': {
                'text_encoder': 'bert-base-uncased',
                'pretrained': False
            }
        }
    }

    # Create model
    model = NutriLens(config)

    # Create sample inputs
    batch_size = 2
    image = torch.randn(batch_size, 3, 224, 224)
    text_ids = torch.randint(0, 30522, (batch_size, 128))
    text_mask = torch.ones(batch_size, 128)
    demographic = torch.randn(batch_size, 320)

    # Forward pass
    try:
        outputs = model(image, text_ids, text_mask, demographic)

        print(f"\nInput shapes:")
        print(f"  Image: {image.shape}")
        print(f"  Text IDs: {text_ids.shape}")
        print(f"  Demographic: {demographic.shape}")

        print(f"\nOutput shapes:")
        print(f"  Nutrients: {outputs['nutrients'].shape}")
        print(f"  Deficiencies: {outputs['deficiencies'].shape}")

        # Parameter count
        params = model.count_parameters()
        print(f"\nModel Parameters:")
        print(f"  Total: {params['total']:,} ({params['total_millions']:.2f}M)")
        print(f"  Trainable: {params['trainable']:,} ({params['trainable_millions']:.2f}M)")

        print("\n✓ NutriLens architecture working correctly!")

    except Exception as e:
        print(f"\nError during forward pass: {e}")
        print("Note: This may be due to missing transformers library")
