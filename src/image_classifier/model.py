import io
import torch
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image


weights = ResNet50_Weights.IMAGENET1K_V2
model = resnet50(weights=weights)
model.eval()

# torchvision bundles the preprocessing transforms that match this model
preprocess = weights.transforms()

# and the human-readable class labels
categories = weights.meta["categories"]

def predict(image_bytes: bytes, top_k: int = 5):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    batch = preprocess(image).unsqueeze(0)

    with torch.no_grad():
        output = model(batch)
        probs = torch.nn.functional.softmax(output[0], dim=0)

    top_probs, top_idxs = torch.topk(probs, top_k)
    return [
        {"label": categories[idx], "confidence": float(prob)}
        for prob, idx in zip(top_probs, top_idxs)
    ]