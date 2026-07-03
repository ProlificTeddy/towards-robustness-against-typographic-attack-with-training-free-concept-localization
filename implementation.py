import torch
import torch.nn as nn
import numpy as np
from torchvision.models import vit_b_16
from torchvision.transforms import Compose, Resize, ToTensor, Normalize
from PIL import Image

class TypographicAttackDefense:
    def __init__(self, model):
        self.model = model
        self.model.eval()

    def extract_attention_weights(self, x):
        """
        Extract attention weights from the Vision Transformer model.
        """
        with torch.no_grad():
            outputs = self.model(x)
            attention_weights = self.model.blocks[-1].attn.attn
        return attention_weights

    def analyze_attention_heads(self, attention_weights):
        """
        Analyze attention heads to identify those disproportionately encoding lexical information.
        """
        head_scores = attention_weights.mean(dim=1).mean(dim=-1)  # Average over spatial dimensions
        return head_scores

    def adjust_attention_weights(self, attention_weights, threshold=0.5):
        """
        Adjust attention weights to mitigate typographic attack effects.
        """
        adjusted_weights = attention_weights.clone()
        head_scores = self.analyze_attention_heads(attention_weights)
        for i, score in enumerate(head_scores):
            if score > threshold:
                adjusted_weights[:, i, :, :] *= 0.5  # Reduce influence of lexical-biased heads
        return adjusted_weights

    def forward_with_defense(self, x):
        """
        Forward pass with adjusted attention weights for defense against typographic attacks.
        """
        with torch.no_grad():
            attention_weights = self.extract_attention_weights(x)
            adjusted_weights = self.adjust_attention_weights(attention_weights)
            self.model.blocks[-1].attn.attn = adjusted_weights
            outputs = self.model(x)
        return outputs

def preprocess_image(image_path):
    """
    Preprocess input image for the Vision Transformer model.
    """
    transform = Compose([
        Resize((224, 224)),
        ToTensor(),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    image = Image.open(image_path).convert("RGB")
    return transform(image).unsqueeze(0)

if __name__ == '__main__':
    # Load a pretrained Vision Transformer model (ViT-B/16)
    model = vit_b_16(pretrained=True)

    # Initialize the defense mechanism
    defense = TypographicAttackDefense(model)

    # Dummy test image
    dummy_image = torch.rand(1, 3, 224, 224)  # Random tensor simulating an image

    # Run the defense mechanism
    outputs = defense.forward_with_defense(dummy_image)

    # Print the outputs
    print("Model outputs after defense:", outputs)