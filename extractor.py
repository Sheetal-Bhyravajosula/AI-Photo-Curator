import torch
import torchvision.models as models
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import v2
import matplotlib.pyplot as plt


resnet18 = models.resnet18(
    weights="DEFAULT"
)  # Load the pre-trained ResNet-18 model with default weights
resnet18.eval()  # Set the model to evaluation mode
resnet18.fc = (
    torch.nn.Identity()
)  # Replace the final fully connected layer with an identity function to get feature embeddings


def extract_features(image_path):
    img = Image.open(image_path).convert("RGB")
    tensor = v2.Compose(
        [
            v2.ToImage(),  # Convert to tensor, only needed if you had a PIL image
            v2.Resize(256),
            v2.CenterCrop(224),
            v2.ToDtype(
                torch.float32, scale=True
            ),  # Convert to float tensor for normalization, scaling pixel values to [0, 1]
            v2.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),  # Normalize using ImageNet mean and std to match the expected input for ResNet models for transfer learning
        ]
    )

    base_tensor = tensor(img)  # Apply the transformations to the image

    resnet_tensor = base_tensor.unsqueeze(
        0
    )  # Add batch dimension, resulting in shape (1, H, W, C)
    with torch.no_grad():  # Disable gradient calculation for inference
        features = resnet18(
            resnet_tensor
        )  # Pass the input tensor through the model to get feature embeddings
    return features