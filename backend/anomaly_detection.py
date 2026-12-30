"""
Decide if an image is an outlier (not a cat or a dog), with DINOv2 Small, a pretrained vision encoder.

The encoder is downloaded the first time (about 85 MB) and saved in ENCODER_PATH.
"""
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image, ImageOps

ENCODER_NAME = "vit_small_patch14_dinov2.lvd142m"
ENCODER_PATH = Path("model/dinov2_small.pt")
IMAGE_SIZE = 224

THRESHOLD = 0.25   # lower = accepts more images as cats or dogs
NEIGHBORS = 5

# Mean and std of the images DINOv2 was trained on (not the ones in normalization.yaml)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def load_encoder():
    """Return the encoder. It is downloaded only if ENCODER_PATH doesn't exist."""
    download = not ENCODER_PATH.exists()
    # num_classes=0 makes the model return the embedding
    encoder = timm.create_model(ENCODER_NAME, pretrained=download, num_classes=0, img_size=IMAGE_SIZE)
    if download:
        torch.save(encoder.state_dict(), ENCODER_PATH)
    else:
        encoder.load_state_dict(torch.load(ENCODER_PATH, weights_only=True))
    return encoder.eval()


def preprocess(image):
    """Return the central square of the image as a normalized tensor (3, 224, 224)."""
    image = ImageOps.exif_transpose(image).convert("RGB")   # rotate phone photos correctly
    # Keep the central square, so that the animal is not stretched
    image = ImageOps.fit(image, (IMAGE_SIZE, IMAGE_SIZE), method=Image.Resampling.BICUBIC)
    x = torch.from_numpy(np.array(image)).permute(2, 0, 1)
    return (x.float() / 255.0 - MEAN) / STD


def encode_images(images, encoder):
    """Return the embeddings of a list of PIL images, with shape (number of images, 384)."""
    batch = torch.stack([preprocess(image) for image in images])
    with torch.inference_mode():
        embeddings = encoder(batch)
    # Length 1, so that the dot product of two embeddings is their cosine similarity
    return torch.nn.functional.normalize(embeddings, dim=1)


def is_outlier(image, encoder, embeddings):
    """Return False if the image looks like the cats and dogs in embeddings, True if it is something else."""
    similarities = encode_images([image], encoder) @ embeddings.T   # cosine similarities, (1, 2000)
    score = similarities.topk(NEIGHBORS).values.mean().item()
    print(f"Similarity score = {score:.2f}", flush=True)
    return score <= THRESHOLD
