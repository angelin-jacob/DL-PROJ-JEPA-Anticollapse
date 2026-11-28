"""Composition of the baseline encoder and latent predictor."""

from __future__ import annotations

from torch import nn

from src.encoders import ConvEncoder
from src.predictors import ConvPredictor


class JEPA(nn.Module):
    def __init__(self, encoder: nn.Module, predictor: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor

    def forward(self, context, target):
        context_embedding = self.encoder(context)
        target_embedding = self.encoder(target)
        prediction = self.predictor(context_embedding)
        return {
            "context_embedding": context_embedding,
            "target_embedding": target_embedding,
            "prediction": prediction,
        }

    def encode(self, inputs):
        return self.encoder(inputs)


def build_baseline_jepa(config) -> JEPA:
    encoder = ConvEncoder(
        in_channels=int(config.dataset.num_chans),
        dims=list(config.model.dims),
        num_res_blocks=list(config.model.num_res_blocks),
        num_frames=int(config.dataset.num_frames),
    )
    predictor = ConvPredictor(channels=encoder.output_dim)
    return JEPA(encoder=encoder, predictor=predictor)
