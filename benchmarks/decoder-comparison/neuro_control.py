"""NeuroSECI graph encoder and decoder refit on the common five-bin inputs."""
from torch import nn
from seci_data.graph_transformer_model import build_model


class NeuroControl(nn.Module):
    def __init__(self, width, mode):
        super().__init__()
        self.modalities = 2 if mode == "fusion" else 1
        self.model = build_model(
            input_dims=[5 * 483] * self.modalities, subject_count=3,
            hidden_dim=64, semantic_dim=64, dropout=0.1,
            encoder_layers=3, decoder_layers=2, heads=4, relation_rank=32,
            modality_dropout=0.0, use_subject_film=False, use_reliability_gate=False,
        )

    def forward(self, x, subject):
        if x.shape[1:] != (5, 483 * self.modalities):
            raise ValueError(f"Unexpected common input dimensions: {x.shape}")
        values = [tokens.reshape(x.size(0), -1) for tokens in x.split(483, dim=-1)]
        return self.model(*values, subject_index=subject)
