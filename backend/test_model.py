"""
Load the trained model and use it to predict a single image.

The files config.yaml and normalization.yaml must be in the same folder as the model.
All three are created by train.py, in the experiment folder.
"""
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image, ImageOps

from architectures.big_cnn_bn_dropout import big_cnn_bn_dropout_model
from architectures.cnn import cnn_model
from architectures.cnn_bn import cnn_bn_model
from architectures.cnn_bn_dropout import cnn_bn_dropout_model

# These must be the same as in the training project
ARCHITECTURES = {
    "cnn": cnn_model,
    "cnn_bn": cnn_bn_model,
    "cnn_bn_dropout": cnn_bn_dropout_model,
    "big_cnn_bn_dropout": big_cnn_bn_dropout_model,
}
CLASSES = ["Cat", "Dog"]   # the position of each class is its label
IMAGE_SIZE = 128


def load_model(model_path):
    """Return the trained model and the mean and std of its training images."""
    folder = Path(model_path).parent
    for path in [Path(model_path), folder / "config.yaml", folder / "normalization.yaml"]:
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing. Copy it from the experiment folder, or set MODEL_PATH")

    with open(folder / "config.yaml") as f:
        architecture = yaml.safe_load(f)["architecture"]

    model = ARCHITECTURES[architecture]()
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()

    with open(folder / "normalization.yaml") as f:
        values = yaml.safe_load(f)
    mean = torch.tensor(values["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(values["std"]).view(1, 3, 1, 1)

    return model, mean, std


def preprocess(image: Image.Image, mean, std):
    """Prepare the image exactly as in training. Returns a tensor (1, 3, 128, 128)."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    # Keep the central square, so that the animal is not stretched
    image = ImageOps.fit(image, (IMAGE_SIZE, IMAGE_SIZE), method=Image.Resampling.BICUBIC)

    x = torch.from_numpy(np.array(image)).permute(2, 0, 1).unsqueeze(0)
    return (x.float() / 255.0 - mean) / std


def predict(image: Image.Image, model, mean, std):
    """Return the predicted class and its confidence (0-1)."""
    with torch.inference_mode():
        logits = model(preprocess(image, mean, std))
    confidence, label = torch.softmax(logits, dim=1).max(dim=1)
    return CLASSES[label.item()], confidence.item()
