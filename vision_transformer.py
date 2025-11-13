import torch
import torch.nn as nn
import math


class ImageEmbedder(nn.Module):
    """ See each input image as a sequence of patches, learn convolutional embeddings
    for each patch, use a learnable positional encoding for each patch's position """

    def __init__(self,
                 image_size: tuple,
                 patch_size: int,
                 d_model: int):
        super().__init__()

        n_channels, height, width = image_size

        self.d_model = d_model

        # Height/width of patches (they are square)
        self.patch_size = patch_size

        # There's one embedding for each patch of the image
        assert height % patch_size == 0 and width % patch_size == 0
        self.nb_patches = width * height // self.patch_size**2

        # Trainable embeddings for the patches
        self.patch_embeddings = nn.Conv2d(in_channels=n_channels,
                                          out_channels=self.d_model,
                                          kernel_size=self.patch_size,
                                          stride=self.patch_size)

    def forward(self, input_images: torch.Tensor):

        # input_shape: [batch_size, n_channels, height, width]

        # embeddings_shape : [batch_size, nb_patches, d_model]
        embeddings = self.patch_embeddings(input_images).flatten(-2).transpose(-1, -2)

        # output_shape: [batch_size, nb_patches, d_model]

        return embeddings


class ScaledDotProductAttention(nn.Module):
    """ Not a decoder model, so upper triangular part of attention scores is not masked """

    def __init__(self):
        super().__init__()

    def forward(self, Q, K, V):

        # Q, K, V shapes : [batch_size, n_heads, nb_patches, d_head]
        d_head = Q.shape[-1]

        scores = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(d_head)
        probs = torch.softmax(scores, dim=-1)

        return torch.matmul(probs, V)


class MultiheadSelfAttention(nn.Module):
    def __init__(self, n_heads: int, d_model: int):
        super().__init__()

        self.n_heads = n_heads

        self.d_heads = int(d_model // n_heads)

        self.wq = nn.Linear(in_features=d_model,
                            out_features=n_heads*self.d_heads)
        self.wk = nn.Linear(in_features=d_model,
                            out_features=n_heads*self.d_heads)
        self.wv = nn.Linear(in_features=d_model,
                            out_features=n_heads*self.d_heads)
        self.wo = nn.Linear(in_features=n_heads*self.d_heads,
                            out_features=d_model)

        self.attention = ScaledDotProductAttention()

    def forward(self, x: torch.Tensor):

        # input shape : [batch_size, nb_patches, d_model]
        Q = self.wq(x)
        K = self.wk(x)
        V = self.wv(x)

        Q = Q.reshape(*Q.shape[:-1], self.n_heads, self.d_heads)
        K = K.reshape(*K.shape[:-1], self.n_heads, self.d_heads)
        V = V.reshape(*V.shape[:-1], self.n_heads, self.d_heads)

        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        head_outputs = self.attention(Q, K, V).transpose(1, 2)

        head_outputs = head_outputs.reshape(x.shape)

        return self.wo(head_outputs)


class FFN(nn.Module):
    """ Using standard dense relu network for the FFN """

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()

        self.w1 = nn.Linear(in_features=d_model,
                            out_features=d_ff)
        self.relu = nn.ReLU()
        self.w2 = nn.Linear(in_features=d_ff,
                            out_features=d_model)

    def forward(self, x: torch.Tensor):

        return self.w2(self.relu(self.w1(x)))


class EncoderBlock(nn.Module):
    """ A vision transformer is essentially a stack of transformer encoder layers,
    each with a self-attention and a feed-forward sublayer"""

    def __init__(self, n_heads, d_model, d_ff):
        super().__init__()

        self.pre_mhsa_norm = nn.LayerNorm(d_model)
        self.pre_ffn_norm = nn.LayerNorm(d_model)

        self.mhsa = MultiheadSelfAttention(n_heads=n_heads, d_model=d_model)
        self.ffn = FFN(d_model=d_model, d_ff=d_ff)

    def forward(self, x: torch.Tensor):

        mhsa_output = x + self.mhsa(self.pre_mhsa_norm(x))

        return mhsa_output + self.ffn(self.pre_ffn_norm(mhsa_output))


class VisionTransformer(nn.Module):
    """ Embed the images, pass through all encoder layers, add final linear projection for classification """

    def __init__(self, image_size, patch_size, d_model, d_ff, n_layers, n_heads, n_classes):
        super().__init__()

        self.image_embedder = ImageEmbedder(
            image_size=image_size, patch_size=patch_size, d_model=d_model)

        self.class_token = nn.Parameter(torch.zeros(1, 1, d_model))

        self.positional_encoder = nn.Parameter(torch.zeros(
            1, 1 + self.image_embedder.nb_patches, d_model))

        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            self.layers.append(EncoderBlock(n_heads, d_model, d_ff))

        self.final_norm = nn.LayerNorm(d_model)

        self.output_linear = nn.Linear(in_features=d_model, out_features=n_classes)

    def forward(self, input_images: torch.Tensor):

        batch_size = input_images.shape[0]

        image_tokens = self.image_embedder(input_images)

        class_tokens = self.class_token.repeat(batch_size, 1, 1)

        x = torch.cat((class_tokens, image_tokens), dim=1)
        x = x + self.positional_encoder

        for layer in self.layers:
            x = layer(x)

        x = self.final_norm(x[:, 0])

        return self.output_linear(x)
