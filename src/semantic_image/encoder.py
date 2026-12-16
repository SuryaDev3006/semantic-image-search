"""Image and text encoders (CLIP). They turn photos and captions into 512-number vectors that can be compared.

The settings must match how each Qdrant collection was built, or search quality silently drops.
"""
from functools import cache

import open_clip
import torch
from PIL import Image, ImageOps

# quickgelu: OpenAI weights were trained with QuickGELU; plain "ViT-B-32" drifts to ~0.95-0.98 cosine vs the stored vectors
MODEL, PRETRAINED = "ViT-B-32-quickgelu", "openai"
# Multilingual CLIP (XLM-R text tower, LAION-5B); the second collection is embedded with it.
MCLIP = {"model": "xlm-roberta-base-ViT-B-32", "pretrained": "laion5b_s13b_b90k"}


@cache
def load(model=MODEL, pretrained=PRETRAINED):
    clip, _, preprocess = open_clip.create_model_and_transforms(model, pretrained=pretrained, device="cpu")
    return clip.eval(), preprocess, open_clip.get_tokenizer(model)


def _unit(vector):
    return (vector / vector.norm(dim=-1, keepdim=True)).tolist()


@torch.no_grad()
def embed_texts(texts, model=MODEL, pretrained=PRETRAINED):
    clip, _, tokenizer = load(model, pretrained)
    return _unit(clip.encode_text(tokenizer(texts)))


def embed_text(text, **model):
    return embed_texts([text], **model)[0]


@torch.no_grad()
def embed_images(images, model=MODEL, pretrained=PRETRAINED):
    clip, preprocess, _ = load(model, pretrained)
    batch = torch.stack([preprocess(ImageOps.exif_transpose(image).convert("RGB")) for image in images])
    return _unit(clip.encode_image(batch))


def embed_image(image: Image.Image, **model):
    return embed_images([image], **model)[0]
