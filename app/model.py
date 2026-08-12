import os
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

device = torch.device("cpu")

CLASSES = [
    "Actinic Keratoses",
    "Basal Cell Carcinoma",
    "Benign Keratosis-like Lesions",
    "Dermatofibroma",
    "Melanoma",
    "Melanocytic Nevi",
    "Vascular Lesions"
]

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "dermaassist_best.pth")

# Initialize ResNet-18 architecture with 7 output classes
model = models.resnet18(weights=None)
num_ftrs = model.fc.in_features
model.fc = torch.nn.Linear(num_ftrs, len(CLASSES))

if os.path.exists(MODEL_PATH):
    try:
        state_dict = torch.load(MODEL_PATH, map_location=device)
        model.load_state_dict(state_dict)
        model.eval()
        print("Model state_dict successfully loaded!")
    except Exception as e:
        print(f"Error loading state dict: {e}")
else:
    print(f"Model file not found at {MODEL_PATH}")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def predict_lesion_image(image: Image.Image):
    tensor_img = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor_img)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)

    confidence, pred_idx = torch.max(probabilities, 0)
    
    idx_val = pred_idx.item()
    predicted_class = CLASSES[idx_val] if idx_val < len(CLASSES) else f"Class_{idx_val}"
    confidence_val = float(confidence.item())
    
    # Return dictionary of plain Python floats
    prob_dict = {
        CLASSES[i] if i < len(CLASSES) else f"Class_{i}": float(prob)
        for i, prob in enumerate(probabilities.tolist())
    }

    return predicted_class, confidence_val, prob_dict