from dataclasses import dataclass


@dataclass
class ViTConfig():

    n_layers: int = 4
    n_heads: int = 4
    d_model: int = 256
    d_ff: int = 4*d_model

    image_size: tuple[int] = (3, 32, 32)
    patch_size: int = 4
