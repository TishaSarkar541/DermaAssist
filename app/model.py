import os
import json
import torch
import torch.nn as nn
import torchvision.models as models

# DEFINE PATHS TO MODEL ASSETS
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "dermaassist_best.pth")
MAPPING_PATH = os.path.join(BASE_DIR, "models", "class_mapping.json")

class DermaModel:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.class_mapping = self._load_class_mapping()
        self.model = self._load_model()

    def _load_class_mapping(self):
        """Loads integer index to disease string mapping from JSON."""
        if not os.path.exists(MAPPING_PATH):
            raise FileNotFoundError(f"Class mapping file not found at {MAPPING_PATH}")
        with open(MAPPING_PATH, "r") as f:
            mapping = json.load(f)
        return {int(k): v for k, v in mapping.items()}

    def _load_model(self):
        """Instantiates ResNet-18 architecture and loads saved weights."""
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model weights file not found at {MODEL_PATH}")
            
        model = models.resnet18(weights=None)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, len(self.class_mapping))
        
        state_dict = torch.load(MODEL_PATH, map_location=self.device)
        model.load_state_dict(state_dict)
        
        model.eval()
        model.to(self.device)
        return model

    def predict(self, image_tensor: torch.Tensor):
        """Runs forward pass on input tensor and returns prediction details."""
        image_tensor = image_tensor.to(self.device)
        
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]
            
            top_prob, top_class_idx = torch.max(probabilities, dim=0)
            
            predicted_class_id = top_class_idx.item()
            confidence = top_prob.item()
            predicted_label = self.class_mapping.get(predicted_class_id, "Unknown")
            
            all_probabilities = {
                self.class_mapping[i]: round(probabilities[i].item(), 4)
                for i in range(len(self.class_mapping))
            }
            
        return {
            "prediction": predicted_label,
            "confidence": round(confidence, 4),
            "class_id": predicted_class_id,
            "all_probabilities": all_probabilities
        }

# Global singleton instance of the model runner
derma_model = DermaModel()