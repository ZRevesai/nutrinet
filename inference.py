"""
Inference Script for NutriLens
Perform nutritional assessment on new food images
"""

import torch
import yaml
import argparse
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json

from nutrilens.models.nutrilens import NutriLens
from nutrilens.interpretability.explainer import InterpretabilityModule
from nutrilens.data.loaders.dataset import get_transforms


class NutriLensInference:
    """
    Inference wrapper for NutriLens model
    """

    def __init__(self, checkpoint_path: str, config_path: str):
        """
        Initialize inference

        Args:
            checkpoint_path: Path to model checkpoint
            config_path: Path to configuration file
        """
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        # Set device
        self.device = torch.device(
            self.config['hardware']['device']
            if torch.cuda.is_available() else 'cpu'
        )
        print(f"Using device: {self.device}")

        # Load model
        print("Loading NutriLens model...")
        self.model = NutriLens(self.config).to(self.device)

        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        print(f"Model loaded from: {checkpoint_path}")
        print(f"Trained for {checkpoint['epoch']} epochs")

        # Create interpretability module
        self.interp_module = InterpretabilityModule(self.config)

        # Create transforms
        self.transform = get_transforms('val', self.config)

        # Initialize tokenizer
        from transformers import BertTokenizer
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        self.max_text_length = 128

        # Nutrient and deficiency names
        self.nutrient_names = ['Calories (kcal)', 'Protein (g)',
                              'Carbohydrates (g)', 'Fat (g)']
        self.deficiency_names = ['Iron', 'Vitamin A', 'Vitamin C', 'Vitamin D',
                                'Calcium', 'Vitamin B12', 'Folate', 'Zinc',
                                'Iodine', 'Magnesium']

    def preprocess_image(self, image_path: str) -> torch.Tensor:
        """
        Preprocess image for inference

        Args:
            image_path: Path to image file

        Returns:
            Preprocessed image tensor [1, 3, 224, 224]
        """
        # Load image
        image = Image.open(image_path).convert('RGB')
        image = np.array(image)

        # Apply transforms
        transformed = self.transform(image=image)
        image_tensor = transformed['image'].unsqueeze(0)  # Add batch dimension

        return image_tensor

    def preprocess_text(self, text: str) -> tuple:
        """
        Preprocess text description

        Args:
            text: Text description

        Returns:
            (text_ids, text_mask) tensors
        """
        encoded = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_text_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )

        return encoded['input_ids'], encoded['attention_mask']

    def preprocess_demographic(self, age: int = 30, gender: str = 'male',
                               bmi: float = 22.0, medical_history: list = None) -> torch.Tensor:
        """
        Preprocess demographic information

        Args:
            age: Age in years
            gender: Gender ('male', 'female', 'other')
            bmi: Body Mass Index
            medical_history: List of medical conditions

        Returns:
            Demographic feature tensor [1, 320]
        """
        features = np.zeros(320, dtype=np.float32)

        # Age (normalized)
        features[0] = age / 100.0

        # Gender (one-hot)
        gender_map = {'male': 1, 'female': 2, 'other': 3}
        gender_idx = gender_map.get(gender.lower(), 0)
        if 1 <= gender_idx <= 3:
            features[gender_idx] = 1.0

        # BMI (normalized)
        features[4] = bmi / 50.0

        # Medical history
        if medical_history:
            condition_indices = {
                'diabetes': 5, 'hypertension': 6, 'heart_disease': 7,
                'kidney_disease': 8, 'liver_disease': 9
            }
            for condition in medical_history:
                if condition in condition_indices:
                    features[condition_indices[condition]] = 1.0

        demographic_tensor = torch.from_numpy(features).unsqueeze(0)  # Add batch dimension

        return demographic_tensor

    @torch.no_grad()
    def predict(self, image_path: str, text_description: str = "",
                age: int = 30, gender: str = 'male', bmi: float = 22.0,
                medical_history: list = None,
                visualize: bool = True, save_path: str = None) -> dict:
        """
        Perform nutritional assessment on food image

        Args:
            image_path: Path to food image
            text_description: Optional text description
            age: Age in years
            gender: Gender
            bmi: Body Mass Index
            medical_history: List of medical conditions
            visualize: Whether to generate visualizations
            save_path: Path to save visualization

        Returns:
            Dictionary with predictions and interpretability results
        """
        # Preprocess inputs
        image_tensor = self.preprocess_image(image_path).to(self.device)

        if not text_description:
            text_description = f"Food image from {Path(image_path).name}"

        text_ids, text_mask = self.preprocess_text(text_description)
        text_ids = text_ids.to(self.device)
        text_mask = text_mask.to(self.device)

        demographic = self.preprocess_demographic(age, gender, bmi, medical_history)
        demographic = demographic.to(self.device)

        # Forward pass
        outputs = self.model(image_tensor, text_ids, text_mask, demographic)

        # Extract predictions
        nutrients = outputs['nutrients'][0].cpu().numpy()
        deficiencies = outputs['deficiencies'][0].cpu().numpy()

        # Create results dictionary
        results = {
            'nutrients': {
                name: float(value)
                for name, value in zip(self.nutrient_names, nutrients)
            },
            'deficiencies': {
                name: float(prob)
                for name, prob in zip(self.deficiency_names, deficiencies)
            },
            'high_risk_deficiencies': [
                self.deficiency_names[i]
                for i, prob in enumerate(deficiencies)
                if prob > 0.5
            ]
        }

        # Generate interpretability analysis
        if visualize:
            # Load original image for visualization
            original_image = Image.open(image_path).convert('RGB')
            original_image = np.array(original_image)
            original_image_resized = Image.fromarray(original_image).resize((224, 224))
            original_image_tensor = self.preprocess_image(image_path)

            # Generate attention heatmap
            if 'encoder_features' in outputs and len(outputs['encoder_features']) > 0:
                attention_map = outputs['encoder_features'][-1]
                heatmap = self.interp_module.generate_attention_heatmap(
                    attention_map, original_image_tensor
                )

                # Create visualization
                self._visualize_results(
                    original_image_resized, heatmap, results, save_path
                )

        # Generate textual explanation
        textual_explanation = self.interp_module.generate_textual_explanation(
            outputs['decoder_features'].unsqueeze(0),
            outputs['nutrients'].unsqueeze(0),
            outputs['deficiencies'].unsqueeze(0)
        )
        results['explanation'] = textual_explanation

        return results

    def _visualize_results(self, original_image, heatmap, results, save_path=None):
        """
        Create visualization of results

        Args:
            original_image: Original image
            heatmap: Attention heatmap
            results: Prediction results
            save_path: Path to save figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Original image
        axes[0, 0].imshow(original_image)
        axes[0, 0].set_title('Original Image', fontsize=14, fontweight='bold')
        axes[0, 0].axis('off')

        # Attention heatmap
        axes[0, 1].imshow(heatmap)
        axes[0, 1].set_title('Attention Heatmap', fontsize=14, fontweight='bold')
        axes[0, 1].axis('off')

        # Nutrient predictions
        nutrients = list(results['nutrients'].values())
        nutrient_labels = [name.split('(')[0].strip() for name in self.nutrient_names]

        axes[1, 0].barh(nutrient_labels, nutrients, color='skyblue')
        axes[1, 0].set_xlabel('Value', fontsize=12)
        axes[1, 0].set_title('Predicted Nutrients', fontsize=14, fontweight='bold')
        axes[1, 0].grid(axis='x', alpha=0.3)

        # Deficiency probabilities
        deficiencies = list(results['deficiencies'].values())
        deficiency_labels = self.deficiency_names

        colors = ['red' if prob > 0.5 else 'green' for prob in deficiencies]
        axes[1, 1].barh(deficiency_labels, deficiencies, color=colors, alpha=0.6)
        axes[1, 1].set_xlabel('Probability', fontsize=12)
        axes[1, 1].set_xlim([0, 1])
        axes[1, 1].set_title('Deficiency Risk', fontsize=14, fontweight='bold')
        axes[1, 1].axvline(x=0.5, color='black', linestyle='--', alpha=0.5)
        axes[1, 1].grid(axis='x', alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Visualization saved to: {save_path}")

        plt.show()

    def batch_predict(self, image_paths: list, output_dir: str = 'results'):
        """
        Perform batch prediction on multiple images

        Args:
            image_paths: List of image paths
            output_dir: Directory to save results

        Returns:
            List of prediction results
        """
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        all_results = []

        for i, image_path in enumerate(image_paths):
            print(f"\nProcessing {i+1}/{len(image_paths)}: {image_path}")

            try:
                # Perform prediction
                results = self.predict(
                    image_path,
                    visualize=True,
                    save_path=f"{output_dir}/result_{i+1}.png"
                )

                all_results.append({
                    'image_path': image_path,
                    'results': results
                })

                # Print results
                print(f"\nNutrient Predictions:")
                for name, value in results['nutrients'].items():
                    print(f"  {name}: {value:.2f}")

                if results['high_risk_deficiencies']:
                    print(f"\nHigh-Risk Deficiencies:")
                    for deficiency in results['high_risk_deficiencies']:
                        print(f"  - {deficiency}")

            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                continue

        # Save batch results to JSON
        results_file = f"{output_dir}/batch_results.json"
        with open(results_file, 'w') as f:
            json.dump(all_results, f, indent=2)

        print(f"\nBatch results saved to: {results_file}")

        return all_results


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='NutriLens Inference')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default='nutrilens/configs/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--image', type=str, required=True,
                       help='Path to food image')
    parser.add_argument('--text', type=str, default='',
                       help='Text description of food')
    parser.add_argument('--age', type=int, default=30,
                       help='Age in years')
    parser.add_argument('--gender', type=str, default='male',
                       choices=['male', 'female', 'other'],
                       help='Gender')
    parser.add_argument('--bmi', type=float, default=22.0,
                       help='Body Mass Index')
    parser.add_argument('--output', type=str, default='result.png',
                       help='Output visualization path')

    args = parser.parse_args()

    # Create inference engine
    inference = NutriLensInference(args.checkpoint, args.config)

    # Perform prediction
    results = inference.predict(
        image_path=args.image,
        text_description=args.text,
        age=args.age,
        gender=args.gender,
        bmi=args.bmi,
        visualize=True,
        save_path=args.output
    )

    # Print results
    print("\n" + "=" * 60)
    print("NUTRITIONAL ASSESSMENT RESULTS")
    print("=" * 60)

    print("\nPredicted Nutrients:")
    for name, value in results['nutrients'].items():
        print(f"  {name}: {value:.2f}")

    print("\nDeficiency Risk:")
    for name, prob in results['deficiencies'].items():
        risk_level = "HIGH" if prob > 0.5 else "LOW"
        print(f"  {name}: {prob:.2%} ({risk_level})")

    if results['high_risk_deficiencies']:
        print("\nHigh-Risk Deficiencies Detected:")
        for deficiency in results['high_risk_deficiencies']:
            print(f"  - {deficiency}")

    print("\nExplanation:")
    print(results['explanation'])

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
