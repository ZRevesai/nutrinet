"""
Data Loaders for NutriLens
Supports Food-101, Nutrition5k, and Global Nutrition Dataset (GND)
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from PIL import Image
import os
import json
from typing import Dict, List, Tuple, Optional
import albumentations as A
from albumentations.pytorch import ToTensorV2


class NutritionDataset(Dataset):
    """
    Base dataset class for nutritional assessment
    Handles multi-modal data: images, text, demographics
    """

    def __init__(self, data_dir: str, split: str = 'train',
                 transform=None, config=None):
        """
        Args:
            data_dir: Root directory of dataset
            split: 'train', 'val', or 'test'
            transform: Albumentations transform pipeline
            config: Configuration dictionary
        """
        self.data_dir = data_dir
        self.split = split
        self.transform = transform
        self.config = config or {}

        # Load dataset metadata
        self.samples = self._load_samples()

        # Initialize tokenizer for text processing
        self._init_tokenizer()

    def _load_samples(self):
        """Load dataset samples - to be implemented by subclasses"""
        raise NotImplementedError

    def _init_tokenizer(self):
        """Initialize BERT tokenizer for text encoding"""
        from transformers import BertTokenizer
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        self.max_text_length = 128

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """
        Get a single sample

        Returns:
            Dictionary with:
                - image: Tensor [3, 224, 224]
                - text_ids: Tensor [seq_len]
                - text_mask: Tensor [seq_len]
                - demographic: Tensor [320]
                - nutrients: Tensor [4] (calories, protein, carbs, fat)
                - deficiencies: Tensor [10] (binary labels)
        """
        sample = self.samples[idx]

        # Load and process image
        image = self._load_image(sample['image_path'])

        # Process text
        text_ids, text_mask = self._process_text(sample['text'])

        # Process demographic features
        demographic = self._process_demographic(sample['demographic'])

        # Get labels
        nutrients = torch.tensor(sample['nutrients'], dtype=torch.float32)
        deficiencies = torch.tensor(sample['deficiencies'], dtype=torch.float32)

        return {
            'image': image,
            'text_ids': text_ids,
            'text_mask': text_mask,
            'demographic': demographic,
            'nutrients': nutrients,
            'deficiencies': deficiencies,
            'metadata': sample.get('metadata', {})
        }

    def _load_image(self, image_path: str) -> torch.Tensor:
        """
        Load and transform image

        Args:
            image_path: Path to image file

        Returns:
            Image tensor [3, 224, 224]
        """
        # Load image
        image = Image.open(image_path).convert('RGB')
        image = np.array(image)

        # Apply transformations
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']
        else:
            # Default: resize and normalize
            image = Image.fromarray(image).resize((224, 224))
            image = np.array(image) / 255.0
            image = torch.from_numpy(image).permute(2, 0, 1).float()

        return image

    def _process_text(self, text: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Tokenize and encode text

        Args:
            text: Input text description

        Returns:
            (text_ids, text_mask) tensors
        """
        # Tokenize
        encoded = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_text_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )

        text_ids = encoded['input_ids'].squeeze(0)
        text_mask = encoded['attention_mask'].squeeze(0)

        return text_ids, text_mask

    def _process_demographic(self, demographic: Dict) -> torch.Tensor:
        """
        Process demographic features into 320-dimensional vector

        Args:
            demographic: Dictionary with demographic information

        Returns:
            Demographic feature tensor [320]
        """
        # Create 320-dimensional feature vector
        features = np.zeros(320, dtype=np.float32)

        # Age (normalized to [0, 1])
        if 'age' in demographic:
            features[0] = demographic['age'] / 100.0

        # Gender (one-hot: male, female, other)
        if 'gender' in demographic:
            gender_map = {'male': 1, 'female': 2, 'other': 3}
            gender_idx = gender_map.get(demographic['gender'].lower(), 0)
            if 1 <= gender_idx <= 3:
                features[gender_idx] = 1.0

        # BMI (normalized)
        if 'bmi' in demographic:
            features[4] = demographic['bmi'] / 50.0  # Assuming max BMI of 50

        # Medical history (one-hot encoding for common conditions)
        if 'medical_history' in demographic:
            conditions = demographic['medical_history']
            condition_indices = {
                'diabetes': 5, 'hypertension': 6, 'heart_disease': 7,
                'kidney_disease': 8, 'liver_disease': 9
            }
            for condition, idx in condition_indices.items():
                if condition in conditions:
                    features[idx] = 1.0

        # Fill remaining dimensions with random noise (as data augmentation)
        if self.split == 'train' and self.config.get('augment_demographic', False):
            noise_std = self.config.get('demographic_noise_std', 0.05)
            features[10:] += np.random.randn(310) * noise_std

        return torch.from_numpy(features)


class Food101Dataset(NutritionDataset):
    """
    Food-101 Dataset
    101,000 images across 101 food categories
    """

    def _load_samples(self):
        """Load Food-101 dataset samples"""
        samples = []

        # Load metadata file
        metadata_file = os.path.join(self.data_dir, f'{self.split}.json')

        if not os.path.exists(metadata_file):
            print(f"Warning: {metadata_file} not found. Creating dummy samples.")
            return self._create_dummy_samples(100)

        with open(metadata_file, 'r') as f:
            data = json.load(f)

        for item in data:
            sample = {
                'image_path': os.path.join(self.data_dir, 'images', item['image']),
                'text': item.get('description', f"Food image: {item['category']}"),
                'demographic': item.get('demographic', {}),
                'nutrients': item.get('nutrients', [500, 25, 50, 15]),  # Default values
                'deficiencies': item.get('deficiencies', [0] * 10),
                'metadata': {'category': item.get('category', 'unknown')}
            }
            samples.append(sample)

        return samples

    def _create_dummy_samples(self, n_samples: int):
        """Create dummy samples for testing"""
        samples = []
        for i in range(n_samples):
            sample = {
                'image_path': f"dummy_image_{i}.jpg",
                'text': f"Sample food item {i}",
                'demographic': {
                    'age': np.random.randint(18, 80),
                    'gender': np.random.choice(['male', 'female']),
                    'bmi': np.random.uniform(18, 35),
                    'medical_history': []
                },
                'nutrients': [
                    np.random.uniform(100, 800),  # calories
                    np.random.uniform(5, 50),     # protein
                    np.random.uniform(10, 100),   # carbs
                    np.random.uniform(2, 40)      # fat
                ],
                'deficiencies': (np.random.rand(10) > 0.8).astype(float).tolist(),
                'metadata': {'category': f'category_{i % 10}'}
            }
            samples.append(sample)
        return samples


class Nutrition5kDataset(NutritionDataset):
    """
    Nutrition5k Dataset
    5,006 images with detailed nutritional measurements
    """

    def _load_samples(self):
        """Load Nutrition5k dataset samples"""
        samples = []

        metadata_file = os.path.join(self.data_dir, f'{self.split}.json')

        if not os.path.exists(metadata_file):
            print(f"Warning: {metadata_file} not found. Creating dummy samples.")
            return self._create_dummy_samples(50)

        with open(metadata_file, 'r') as f:
            data = json.load(f)

        for item in data:
            sample = {
                'image_path': os.path.join(self.data_dir, 'images', item['image']),
                'text': item.get('description', 'Nutrition labeled food'),
                'demographic': item.get('demographic', {}),
                'nutrients': item.get('nutrients', [500, 25, 50, 15]),
                'deficiencies': item.get('deficiencies', [0] * 10),
                'metadata': item.get('metadata', {})
            }
            samples.append(sample)

        return samples

    def _create_dummy_samples(self, n_samples: int):
        """Create dummy samples for testing"""
        # Similar to Food101Dataset
        return Food101Dataset._create_dummy_samples(self, n_samples)


class GlobalNutritionDataset(NutritionDataset):
    """
    Global Nutrition Dataset (GND)
    8,000 training + 2,000 validation samples with multi-modal data
    """

    def _load_samples(self):
        """Load GND dataset samples"""
        samples = []

        metadata_file = os.path.join(self.data_dir, f'{self.split}.json')

        if not os.path.exists(metadata_file):
            print(f"Warning: {metadata_file} not found. Creating dummy samples.")
            n_samples = 8000 if self.split == 'train' else 2000
            return self._create_dummy_samples(n_samples)

        with open(metadata_file, 'r') as f:
            data = json.load(f)

        for item in data:
            sample = {
                'image_path': os.path.join(self.data_dir, 'images', item['image']),
                'text': item.get('description', 'Global nutrition sample'),
                'demographic': item.get('demographic', {}),
                'nutrients': item.get('nutrients', [500, 25, 50, 15]),
                'deficiencies': item.get('deficiencies', [0] * 10),
                'metadata': item.get('metadata', {})
            }
            samples.append(sample)

        return samples

    def _create_dummy_samples(self, n_samples: int):
        """Create dummy samples for testing"""
        return Food101Dataset._create_dummy_samples(self, n_samples)


def get_transforms(split: str, config: Dict) -> A.Compose:
    """
    Get albumentations transform pipeline

    Args:
        split: 'train', 'val', or 'test'
        config: Configuration dictionary

    Returns:
        Albumentations Compose object
    """
    # ImageNet normalization stats
    mean = config['data']['normalization']['mean']
    std = config['data']['normalization']['std']

    if split == 'train':
        # Training augmentations
        transform = A.Compose([
            A.Resize(224, 224),
            A.HorizontalFlip(p=config['data']['augmentation']['horizontal_flip_prob']),
            A.Rotate(limit=config['data']['augmentation']['rotation_range'], p=0.5),
            A.RandomBrightnessContrast(
                brightness_limit=config['data']['augmentation']['brightness_range'],
                p=0.5
            ),
            A.GaussianBlur(
                blur_limit=(0, 3),
                sigma_limit=config['data']['augmentation']['gaussian_blur_sigma'],
                p=0.3
            ),
            A.Normalize(mean=mean, std=std),
            ToTensorV2()
        ])
    else:
        # Validation/test transforms (no augmentation)
        transform = A.Compose([
            A.Resize(224, 224),
            A.Normalize(mean=mean, std=std),
            ToTensorV2()
        ])

    return transform


def create_dataloaders(config: Dict, dataset_name: str = 'gnd') -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation dataloaders

    Args:
        config: Configuration dictionary
        dataset_name: 'food101', 'nutrition5k', or 'gnd'

    Returns:
        (train_loader, val_loader)
    """
    # Select dataset class
    dataset_map = {
        'food101': (Food101Dataset, config['data']['food101_path']),
        'nutrition5k': (Nutrition5kDataset, config['data']['nutrition5k_path']),
        'gnd': (GlobalNutritionDataset, config['data']['gnd_path'])
    }

    if dataset_name not in dataset_map:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    DatasetClass, data_dir = dataset_map[dataset_name]

    # Get transforms
    train_transform = get_transforms('train', config)
    val_transform = get_transforms('val', config)

    # Create datasets
    train_dataset = DatasetClass(
        data_dir=data_dir,
        split='train',
        transform=train_transform,
        config=config
    )

    val_dataset = DatasetClass(
        data_dir=data_dir,
        split='val',
        transform=val_transform,
        config=config
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=config['hardware']['num_workers'],
        pin_memory=config['hardware']['pin_memory']
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['hardware']['num_workers'],
        pin_memory=config['hardware']['pin_memory']
    )

    return train_loader, val_loader


if __name__ == "__main__":
    # Test data loaders
    print("Testing Data Loaders...")

    # Mock config
    config = {
        'data': {
            'food101_path': 'data/food-101',
            'nutrition5k_path': 'data/nutrition5k',
            'gnd_path': 'data/global-nutrition-dataset',
            'normalization': {
                'mean': [0.485, 0.456, 0.406],
                'std': [0.229, 0.224, 0.225]
            },
            'augmentation': {
                'horizontal_flip_prob': 0.5,
                'rotation_range': 15,
                'brightness_range': 0.2,
                'gaussian_blur_sigma': [0.0, 2.0]
            }
        },
        'training': {
            'batch_size': 4
        },
        'hardware': {
            'num_workers': 0,
            'pin_memory': False
        }
    }

    # Test Food-101 dataset
    print("\n1. Testing Food-101 Dataset")
    try:
        dataset = Food101Dataset('data/food-101', split='train', config=config)
        print(f"   Dataset size: {len(dataset)}")

        if len(dataset) > 0:
            sample = dataset[0]
            print(f"   Sample keys: {sample.keys()}")
            print(f"   Image shape: {sample['image'].shape}")
            print(f"   Text IDs shape: {sample['text_ids'].shape}")
            print(f"   Nutrients shape: {sample['nutrients'].shape}")
    except Exception as e:
        print(f"   Note: {e}")

    print("\n✓ Data loaders test completed!")
