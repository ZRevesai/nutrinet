# NutriLens: Interpretable Nutrition Assessment System

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**NutriLens** is an attention-guided encoder-decoder architecture for interpretable nutritional assessment in resource-constrained settings. The system processes multi-modal data (food images, textual descriptions, and demographic information) to predict nutritional content and identify potential deficiencies with full interpretability.

## 🎯 Key Features

- **Multi-Modal Processing**: Integrates image, text, and demographic data for comprehensive assessment
- **Interpretable Architecture**: Built-in attention mechanisms and SHAP-based explanations
- **Resource Efficient**: 14.2M parameters, 2.1 GFLOPs, 15.2ms inference time
- **Clinical Accuracy**: 47.1 kcal MAE, 0.84 R², 0.82 F1-score, 0.76 USDA alignment
- **Real-time Deployment**: Runs on standard hardware (4GB RAM, CPU-only)

## 📋 Table of Contents

- [Architecture Overview](#architecture-overview)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Dataset Preparation](#dataset-preparation)
- [Training](#training)
- [Inference](#inference)
- [Interpretability](#interpretability)
- [Results](#results)
- [Citation](#citation)

## 🏗️ Architecture Overview

NutriLens consists of three main components:

### 1. Multi-Modal Encoders
- **Image Encoder**: ResNet50-based visual feature extraction (2048-d)
- **Text Encoder**: BERT-based textual embedding (512-d)
- **Demographic Encoder**: 3-layer feedforward network (320-d)

### 2. Attention-Guided Encoder-Decoder
- **Encoder**: 5-layer convolutional pathway (32→64→128→256→512 channels)
- **Decoder**: 5-layer upsampling pathway with skip connections
- **Attention Mechanisms**:
  - Channel attention (squeeze-and-excitation)
  - Spatial attention (pooling-based)
  - Cross-modal attention (multi-head self-attention)

### 3. Interpretability Module
- **L1**: Nutrition-aware attention maps
- **L2**: Cross-modal fusion visualization
- **L3**: SHAP-based feature attribution

## 🔧 Installation

### Prerequisites
- Python 3.8 or higher
- CUDA 11.0+ (optional, for GPU acceleration)

### Install from Source

```bash
# Clone the repository
git clone https://github.com/ZRevesai/nutrinet.git
cd nutrinet

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Install as Package

```bash
pip install -e .
```

## 🚀 Quick Start

### Basic Inference

```python
from nutrilens import NutriLens
from inference import NutriLensInference

# Initialize inference engine
inference = NutriLensInference(
    checkpoint_path='checkpoints/best_model.pth',
    config_path='nutrilens/configs/config.yaml'
)

# Perform nutritional assessment
results = inference.predict(
    image_path='path/to/food_image.jpg',
    text_description='Grilled chicken salad with vegetables',
    age=30,
    gender='female',
    bmi=22.5,
    visualize=True,
    save_path='results/output.png'
)

# Print results
print("Predicted Nutrients:")
for nutrient, value in results['nutrients'].items():
    print(f"  {nutrient}: {value:.2f}")

print("\nHigh-Risk Deficiencies:")
for deficiency in results['high_risk_deficiencies']:
    print(f"  - {deficiency}")
```

### Command Line Inference

```bash
python inference.py \
    --checkpoint checkpoints/best_model.pth \
    --config nutrilens/configs/config.yaml \
    --image path/to/food_image.jpg \
    --text "Grilled chicken salad" \
    --age 30 \
    --gender female \
    --bmi 22.5 \
    --output results/result.png
```

## 📊 Dataset Preparation

NutriLens supports three datasets:

### 1. Food-101
- 101,000 images across 101 categories
- Download: [Food-101 Dataset](https://www.kaggle.com/datasets/dansbecker/food-101)

### 2. Nutrition5k
- 5,006 images with detailed nutritional measurements
- Download: [Nutrition5k Dataset](https://github.com/google-research-datasets/Nutrition5k)

### 3. Global Nutrition Dataset (GND)
- 8,000 training + 2,000 validation samples
- Multi-modal data with demographics

### Dataset Structure

Organize your datasets as follows:

```
data/
├── food-101/
│   ├── images/
│   ├── train.json
│   └── val.json
├── nutrition5k/
│   ├── images/
│   ├── train.json
│   └── val.json
└── global-nutrition-dataset/
    ├── images/
    ├── train.json
    └── val.json
```

### Dataset JSON Format

```json
[
  {
    "image": "image_001.jpg",
    "description": "Grilled chicken with rice and vegetables",
    "demographic": {
      "age": 35,
      "gender": "female",
      "bmi": 24.5,
      "medical_history": ["diabetes"]
    },
    "nutrients": [520.0, 42.0, 65.0, 8.0],
    "deficiencies": [0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
    "metadata": {
      "category": "main_course"
    }
  }
]
```

## 🎓 Training

### Basic Training

```bash
python train.py --config nutrilens/configs/config.yaml
```

### Resume Training

```bash
python train.py \
    --config nutrilens/configs/config.yaml \
    --resume checkpoints/checkpoint_epoch_50.pth
```

### Training with Custom Configuration

```python
import yaml
from train import Trainer

# Load and modify config
with open('nutrilens/configs/config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Customize settings
config['training']['batch_size'] = 64
config['training']['num_epochs'] = 200
config['training']['learning_rate'] = 0.0005

# Save custom config
with open('nutrilens/configs/custom_config.yaml', 'w') as f:
    yaml.dump(config, f)

# Train with custom config
trainer = Trainer('nutrilens/configs/custom_config.yaml')
trainer.train()
```

### Training Configuration

Key configuration parameters in `config.yaml`:

```yaml
training:
  batch_size: 32
  num_epochs: 150
  learning_rate: 0.001
  weight_decay: 0.001

  loss_weights:
    nutrient: 0.4      # α
    deficiency: 0.3    # β
    interpretability: 0.3  # γ

  regularization:
    sparsity_lambda: 0.1
    consistency_lambda: 0.3

  early_stopping:
    patience: 20
```

## 🔍 Inference

### Single Image Prediction

```python
from inference import NutriLensInference

# Initialize
inference = NutriLensInference(
    checkpoint_path='checkpoints/best_model.pth',
    config_path='nutrilens/configs/config.yaml'
)

# Predict
results = inference.predict(
    image_path='food.jpg',
    text_description='Pizza with pepperoni and vegetables',
    age=28,
    gender='male',
    bmi=23.0,
    medical_history=['hypertension'],
    visualize=True
)
```

### Batch Prediction

```python
# List of images
image_paths = [
    'images/meal1.jpg',
    'images/meal2.jpg',
    'images/meal3.jpg'
]

# Batch inference
results = inference.batch_predict(
    image_paths=image_paths,
    output_dir='results/batch_analysis'
)
```

### Output Format

```python
{
    'nutrients': {
        'Calories (kcal)': 520.3,
        'Protein (g)': 42.1,
        'Carbohydrates (g)': 65.2,
        'Fat (g)': 8.4
    },
    'deficiencies': {
        'Iron': 0.23,
        'Vitamin A': 0.15,
        'Vitamin C': 0.08,
        # ... (10 deficiency types)
    },
    'high_risk_deficiencies': ['Vitamin D', 'Calcium'],
    'explanation': 'Identified food: Grilled chicken salad...'
}
```

## 🔬 Interpretability

### Attention Visualization

```python
from nutrilens.interpretability import InterpretabilityModule

# Initialize interpretability module
interp_module = InterpretabilityModule(config)

# Generate attention heatmap
heatmap = interp_module.generate_attention_heatmap(
    attention_weights=attention_maps,
    original_image=image_tensor
)

# Visualize
import matplotlib.pyplot as plt
plt.imshow(heatmap)
plt.title('Nutrition-Aware Attention')
plt.axis('off')
plt.show()
```

### SHAP Analysis

```python
# Compute SHAP values
shap_values = interp_module.compute_shap_values(
    model=model,
    input_data=input_dict
)

# Compute importance scores (Equation 7)
importance_scores = interp_module.compute_importance_scores(
    attention_weights=attention_maps,
    shap_values=shap_values
)
```

### Textual Explanations

```python
# Generate human-readable explanation
explanation = interp_module.generate_textual_explanation(
    features=decoder_features,
    nutrients=predicted_nutrients,
    deficiencies=predicted_deficiencies,
    food_items=['Chicken breast', 'Brown rice', 'Broccoli']
)

print(explanation)
```

## 📈 Results

### Performance Metrics

| Metric | NutriLens (Single) | NutriLens (Ensemble) | SOTA Baseline |
|--------|-------------------|----------------------|---------------|
| MAE (kcal) | **47.1** | **46.8** | 52.4 |
| R² | **0.84** | **0.85** | 0.79 |
| F1-Score | **0.82** | **0.83** | 0.80 |
| USDA Alignment | **0.76** | **0.76** | 0.58 |
| Inference Time (ms) | **15.2** | 152.0 | 44.2 |

### Computational Efficiency

| Model | Parameters | FLOPs | Memory | Inference |
|-------|-----------|-------|---------|-----------|
| NutriLens | **14.2M** | **2.1G** | **4.2GB** | **15.2ms** |
| ResNet-50 Baseline | 25.6M | 4.1G | 8.2GB | 42.7ms |
| EnsembleNutrition | 142M | 12.7G | 42GB | 152ms |

### Performance by Food Complexity

| Category | NutriLens | NutriNet | EnsembleNutrition |
|----------|-----------|----------|-------------------|
| Simple Foods | **0.89** | 0.82 | 0.85 |
| Complex Dishes | **0.76** | 0.64 | 0.71 |
| Mixed Ingredients | **0.72** | 0.58 | 0.65 |
| **Average** | **0.79** | 0.68 | 0.74 |

## 📁 Project Structure

```
nutrinet/
├── nutrilens/
│   ├── models/
│   │   ├── nutrilens.py          # Core architecture
│   │   ├── attention.py          # Attention mechanisms
│   │   ├── encoders.py           # Multi-modal encoders
│   │   └── losses.py             # Loss functions
│   ├── data/
│   │   ├── loaders/
│   │   │   └── dataset.py        # Dataset classes
│   │   └── preprocessing/
│   ├── interpretability/
│   │   └── explainer.py          # Interpretability module
│   ├── utils/
│   │   └── metrics.py            # Evaluation metrics
│   └── configs/
│       └── config.yaml           # Configuration
├── train.py                      # Training script
├── inference.py                  # Inference script
├── requirements.txt              # Dependencies
└── README.md                     # This file
```

## 🔬 Technical Details

### Loss Function (Equation 8)

```
L_total = α·L_nutrient + β·L_deficiency + γ·(L_sparse + L_consist)
```

Where:
- **L_nutrient**: MSE for continuous nutrient values
- **L_deficiency**: Binary cross-entropy for deficiency classification
- **L_sparse**: L1 regularization on attention weights
- **L_consist**: Consistency between attention and SHAP attributions
- **α = 0.4, β = 0.3, γ = 0.3**: Loss weights

### Attention Mechanisms

**Channel Attention (Equation 4)**:
```
A_c(F) = σ(W_2(ReLU(W_1(GAP(F)))))
```

**Spatial Attention (Equation 6)**:
```
A_s(F) = σ(Conv([AvgPool(F); MaxPool(F)]))
```

**Cross-Modal Attention (Equation 5)**:
```
Attention(Q, K, V) = softmax(QK^T/√d_k)V
```

## 🤝 Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for details.

### Development Setup

```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Run tests
python -m pytest tests/

# Run linting
flake8 nutrilens/
black nutrilens/
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📚 Citation

If you use NutriLens in your research, please cite:

```bibtex
@article{nutrilens2025,
  title={NutriLens: Interpretable Nutrition Assessment System for Resource-Constrained Settings},
  author={Author, First and Author, Second and Author, Third},
  journal={Digital},
  volume={5},
  number={2},
  pages={23},
  year={2025},
  publisher={MDPI}
}
```

## 🙏 Acknowledgments

This work was supported by:
- [Funding Organization]
- [Dataset Providers]
- [Research Collaborators]

## 📞 Contact

- **Project Lead**: [Name] - [email@domain.com]
- **Issues**: [GitHub Issues](https://github.com/ZRevesai/nutrinet/issues)
- **Discussions**: [GitHub Discussions](https://github.com/ZRevesai/nutrinet/discussions)

## 🔗 Related Resources

- [Paper](https://doi.org/10.3390/digital5020023)
- [Documentation](https://nutrilens.readthedocs.io)
- [Tutorial Videos](https://www.youtube.com/playlist?list=...)
- [Pretrained Models](https://huggingface.co/nutrilens)

---

**NutriLens** - Making nutritional assessment accessible, interpretable, and efficient for everyone.
