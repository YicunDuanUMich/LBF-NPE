import einops  # https://github.com/arogozhnikov/einops
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import distrax

# import torchvision
# import torchvision.transforms as transforms
from jaxtyping import Array, Float, PRNGKeyArray


class MLP(eqx.Module):
    """Multi-Layer Perceptron (MLP) neural network model."""

    layers: list
    output_scale: float
    use_stereographic_proj_norm: bool

    def __init__(
        self,
        layer_sizes,
        key,
        *,
        output_scale: float,
        use_stereographic_proj_norm: bool,
    ):
        """
        Initialize the MLP model.

        Args:
            layer_sizes: A list of integers representing the sizes of each layer in the MLP.
            key: The JAX random key used for initialization.
        """

        self.layers = []
        for feat_in, feat_out in zip(layer_sizes[:-2], layer_sizes[1:-1]):
            key, subkey = jax.random.split(key)
            self.layers.append(
                eqx.nn.Sequential([
                    eqx.nn.Linear(feat_in, feat_out, use_bias=True, key=subkey),
                    eqx.nn.LayerNorm(shape=(feat_out, )),
                    lambda x, key: jax.nn.relu(x),
                ])
            )

        key, subkey = jax.random.split(key)
        self.layers.append(
            eqx.nn.Linear(layer_sizes[-2], 
                          layer_sizes[-1] - 1 if use_stereographic_proj_norm else layer_sizes[-1], 
                          use_bias=True, 
                          key=subkey)
        )
        self.output_scale = output_scale
        self.use_stereographic_proj_norm = use_stereographic_proj_norm

    def stereographic_projection(self, x):
        norm_sq = (x ** 2).sum(axis=-1, keepdims=True)
        x = 2 * x / (1 + norm_sq)
        last_one = (1 - norm_sq) / (1 + norm_sq)
        return jnp.concat([x, last_one], axis=-1)

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        if self.use_stereographic_proj_norm:
            return self.stereographic_projection(x) * self.output_scale
        else:
            return x * self.output_scale


class AttentionBlock(eqx.Module):
    attention: eqx.nn.MultiheadAttention
    linear1: eqx.nn.Linear
    linear2: eqx.nn.Linear
    layer_norm1: eqx.nn.LayerNorm
    layer_norm2: eqx.nn.LayerNorm

    def __init__(
        self,
        input_shape: int,
        hidden_dim: int,
        num_heads: int,
        key: PRNGKeyArray,
    ):
        key1, key2, key3 = jr.split(key, 3)

        self.linear1 = eqx.nn.Linear(input_shape, hidden_dim, key=key1)
        self.layer_norm1 = eqx.nn.LayerNorm((hidden_dim, ))
        
        self.attention = eqx.nn.MultiheadAttention(num_heads, hidden_dim, key=key2)

        self.linear2 = eqx.nn.Linear(hidden_dim, input_shape, key=key3)
        self.layer_norm2 = eqx.nn.LayerNorm((input_shape, ))

    def __call__(
        self,
        x: Float[Array, "num_patches embedding_dim"],
    ) -> Float[Array, "num_patches embedding_dim"]:
        input_x = jax.vmap(self.linear1)(x)
        input_x = jax.vmap(self.layer_norm1)(input_x)
        input_x = jax.nn.gelu(input_x)
        
        input_x = input_x + self.attention(input_x, input_x, input_x)

        input_x = jax.vmap(self.linear2)(input_x)
        input_x = jax.vmap(self.layer_norm2)(input_x)
        input_x = jax.nn.gelu(input_x)

        return input_x + x


class MyTransformer(eqx.Module):
    attention_blocks: list[AttentionBlock]
    linear1: eqx.nn.Sequential
    linear2: eqx.nn.Sequential
    sequence_len: int
    num_layers: int
    output_scale: float
    use_stereographic_proj_norm: bool

    def __init__(
        self,
        in_dim: int,
        sequence_len: int,
        embedding_dim: int,
        hidden_dim: int,
        num_heads: int,
        num_layers: int,
        num_classes: int,
        key: int,
        *,
        output_scale: float,
        use_stereographic_proj_norm: bool,
    ):
        key = jax.random.PRNGKey(key)
        key1, key2 = jr.split(key, 2)
        self.linear1 = eqx.nn.Sequential([
            eqx.nn.Linear(in_dim, embedding_dim, key=key1),
            eqx.nn.LayerNorm((embedding_dim, )),
            lambda x, key: jax.nn.gelu(x),
            eqx.nn.Linear(embedding_dim, embedding_dim, key=key1),
            eqx.nn.LayerNorm((embedding_dim, )),
            lambda x, key: jax.nn.gelu(x),
        ])
        self.num_layers = num_layers
        self.sequence_len = sequence_len
        self.attention_blocks = [
            AttentionBlock(embedding_dim // self.sequence_len, 
                           hidden_dim // self.sequence_len, 
                           num_heads,  
                           key2)
            for _ in range(self.num_layers)
        ]
        self.linear2 = eqx.nn.Sequential([
            eqx.nn.Linear(embedding_dim, embedding_dim, key=key1),
            eqx.nn.LayerNorm((embedding_dim, )),
            lambda x, key: jax.nn.gelu(x),
            eqx.nn.Linear(embedding_dim, 
                          num_classes - 1 if use_stereographic_proj_norm else num_classes, 
                          key=key1),
        ])
        
        self.output_scale = output_scale
        self.use_stereographic_proj_norm = use_stereographic_proj_norm

    def stereographic_projection(self, x):
        norm_sq = (x ** 2).sum(axis=-1, keepdims=True)
        x = 2 * x / (1 + norm_sq)
        last_one = (1 - norm_sq) / (1 + norm_sq)
        return jnp.concat([x, last_one], axis=-1)

    def __call__(
        self,
        x: Float[Array, "channels height width"],
    ) -> Float[Array, "num_classes"]:
        x = self.linear1(x)  # (in_dim, ) -> (embedding_dim, )
        x = x.reshape(self.sequence_len, -1)

        for block in self.attention_blocks:
            x = block(x)

        x = x.reshape(-1)
        x = self.linear2(x)
        if self.use_stereographic_proj_norm:
            return self.stereographic_projection(x) * self.output_scale
        else:
            return x * self.output_scale


class RealNVP(eqx.Module):
    masks: list[list[float]]
    scale_nets: list[eqx.nn.Sequential]
    loc_nets: list[eqx.nn.Sequential]

    def __init__(self, 
                 iters: int,
                 key: int, 
                 hidden_dim: int):
        self.masks = [[0.0, 1.0], [1.0, 0.0]] * iters
        key = jr.PRNGKey(key)
        keys = jr.split(key, len(self.masks) * 2)
        self.scale_nets = [self.make_mlp(in_dim=3, 
                                hidden_dim=hidden_dim, 
                                out_dim=2,
                                use_tanh=True, 
                                key=k)
                           for k in keys[:len(self.masks)]]
        self.loc_nets = [self.make_mlp(in_dim=3, 
                                hidden_dim=hidden_dim, 
                                out_dim=2,
                                use_tanh=False, 
                                key=k)
                        for k in keys[len(self.masks):]]

    @classmethod
    def make_mlp(cls,
                in_dim,
                hidden_dim, 
                out_dim, 
                use_tanh: bool,
                key):
        keys = jr.split(key, 3)
        layers = [
            eqx.nn.Linear(in_dim, hidden_dim, key=keys[0]),
            lambda x, key: jax.nn.relu(x),
            eqx.nn.Linear(hidden_dim, hidden_dim, key=keys[1]),
            lambda x, key: jax.nn.relu(x),
            eqx.nn.Linear(hidden_dim, out_dim, key=keys[2]),
        ]
        if use_tanh:
            layers.append(lambda x, key: jax.nn.tanh(x))
        return eqx.nn.Sequential(layers)

    @property
    def prior(self):
        return distrax.MultivariateNormalDiag(loc=jnp.zeros(2), 
                                              scale_diag=jnp.ones(2))

    @eqx.filter_jit
    def g(self, z, cond):
        x = z
        for m, l, s in zip(self.masks, 
                           self.loc_nets, 
                           self.scale_nets,
                           strict=True):
            m = jnp.array(m)
            x_ = x * m
            x_w_cond = jnp.concat([x_, cond], axis=-1)
            scale = s(x_w_cond) * (1 - m)
            loc = l(x_w_cond) * (1 - m)
            x = x_ + (1 - m) * (x * jnp.exp(scale) + loc)
        return x

    @eqx.filter_jit
    def f(self, x, cond):
        log_det_J = jnp.zeros((1, ))
        z = x
        for m, l, s in zip(self.masks[::-1],
                            self.loc_nets[::-1],
                            self.scale_nets[::-1],
                            strict=True):
            m = jnp.array(m)
            z_ = z * m
            z_w_cond = jnp.concat([z_, cond], axis=-1)
            scale = s(z_w_cond) * (1 - m)
            loc = l(z_w_cond) * (1 - m)
            z = (1 - m) * (z - loc) * jnp.exp(-scale) + z_
            log_det_J -= jnp.sum(scale, axis=-1)
        return z, log_det_J

    @eqx.filter_jit
    def log_prob(self, x, cond):
        z, logp = self.f(x, cond)
        return self.prior.log_prob(z) + logp

    @eqx.filter_jit
    def post_log_prob(self, cond, eval_pts):
        assert cond.ndim == 1
        assert cond.shape[0] == 1
        return jax.vmap(self.log_prob, in_axes=(0, None))(eval_pts, cond).squeeze(-1)


# class RealNVP(eqx.Module):
#     scale_nets: list[eqx.nn.Sequential]
#     loc_nets: list[eqx.nn.Sequential]

#     def __init__(self, 
#                  iters: int,
#                  key: int, 
#                  hidden_dim: int):
#         key = jr.PRNGKey(key)
#         keys = jr.split(key, iters * 2)
#         self.scale_nets = [self.make_mlp(in_dim=2, 
#                                         hidden_dim=hidden_dim, 
#                                         out_dim=1,
#                                         use_tanh=True, 
#                                         key=k)
#                            for k in keys[:iters]]
#         self.loc_nets = [self.make_mlp(in_dim=2, 
#                                 hidden_dim=hidden_dim, 
#                                 out_dim=1,
#                                 use_tanh=False, 
#                                 key=k)
#                         for k in keys[iters:]]

#     @classmethod
#     def make_mlp(cls,
#                 in_dim,
#                 hidden_dim, 
#                 out_dim, 
#                 use_tanh: bool,
#                 key):
#         keys = jr.split(key, 3)
#         layers = [
#             eqx.nn.Linear(in_dim, hidden_dim, key=keys[0]),
#             lambda x, key: jax.nn.relu(x),
#             eqx.nn.Linear(hidden_dim, hidden_dim, key=keys[1]),
#             lambda x, key: jax.nn.relu(x),
#             eqx.nn.Linear(hidden_dim, out_dim, key=keys[2]),
#         ]
#         if use_tanh:
#             layers.append(lambda x, key: jax.nn.tanh(x))
#         return eqx.nn.Sequential(layers)

#     @property
#     def prior(self):
#         return distrax.Normal(loc=jnp.zeros(1), scale=jnp.ones(1))

#     def g(self, z, cond):
#         x = z
#         for l, s in zip(self.loc_nets, 
#                            self.scale_nets,
#                            strict=True):
#             x_w_cond = jnp.concat([x, cond], axis=-1)
#             scale = s(x_w_cond)
#             loc = l(x_w_cond)
#             x = x * jnp.exp(scale) + loc
#         return x

#     def f(self, x, cond):
#         log_det_J = jnp.zeros((1, ))
#         z = x
#         for l, s in zip(self.loc_nets[::-1],
#                            self.scale_nets[::-1],
#                            strict=True):
#             z_w_cond = jnp.concat([z, cond], axis=-1)
#             scale = s(z_w_cond)
#             loc = l(z_w_cond)
#             z = (z - loc) * jnp.exp(-scale)
#             log_det_J -= jnp.sum(scale, axis=-1)
#         return z, log_det_J

#     def log_prob(self, x, cond):
#         z, logp = self.f(x, cond)
#         return self.prior.log_prob(z) + logp

#     def post_log_prob(self, cond, eval_pts):
#         assert cond.ndim == 1
#         assert cond.shape[0] == 1
#         return jax.vmap(self.log_prob, in_axes=(0, None))(eval_pts, cond).squeeze(-1)


class PatchEmbedding(eqx.Module):
    linear: eqx.nn.Embedding
    patch_size: int

    def __init__(
        self,
        input_channels: int,
        output_shape: int,
        patch_size: int,
        key: PRNGKeyArray,
    ):
        self.patch_size = patch_size

        self.linear = eqx.nn.Linear(
            self.patch_size**2 * input_channels,
            output_shape,
            key=key,
        )

    def __call__(
        self, x: Float[Array, "channels height width"]
    ) -> Float[Array, "num_patches embedding_dim"]:
        x = einops.rearrange(
            x,
            "c (h ph) (w pw) -> (h w) (c ph pw)",
            ph=self.patch_size,
            pw=self.patch_size,
        )
        x = jax.vmap(self.linear)(x)

        return x


class VisionTransformer(eqx.Module):
    patch_embedding: PatchEmbedding
    positional_embedding: jnp.ndarray
    cls_token: jnp.ndarray
    attention_blocks: list[AttentionBlock]
    dropout: eqx.nn.Dropout
    mlp: eqx.nn.Sequential
    num_layers: int

    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int,
        num_heads: int,
        num_layers: int,
        dropout_rate: float,
        patch_size: int,
        num_patches: int,
        num_classes: int,
        key: PRNGKeyArray,
    ):
        key1, key2, key3, key4, key5 = jr.split(key, 5)

        self.patch_embedding = PatchEmbedding(1, embedding_dim, patch_size, key1)

        self.positional_embedding = jr.normal(key2, (num_patches + 1, embedding_dim))

        self.cls_token = jr.normal(key3, (1, embedding_dim))

        self.num_layers = num_layers

        self.attention_blocks = [
            AttentionBlock(embedding_dim, hidden_dim, num_heads, dropout_rate, key4)
            for _ in range(self.num_layers)
        ]

        self.dropout = eqx.nn.Dropout(dropout_rate)

        self.mlp = eqx.nn.Sequential(
            [
                eqx.nn.LayerNorm(embedding_dim),
                eqx.nn.Linear(embedding_dim, num_classes, key=key5),
            ]
        )

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        enable_dropout: bool,
        key: PRNGKeyArray,
    ) -> Float[Array, "num_classes"]:
        x = self.patch_embedding(x)

        x = jnp.concatenate((self.cls_token, x), axis=0)

        x += self.positional_embedding[
            : x.shape[0]
        ]  # Slice to the same length as x, as the positional embedding may be longer.

        dropout_key, *attention_keys = jr.split(key, num=self.num_layers + 1)

        x = self.dropout(x, inference=not enable_dropout, key=dropout_key)

        for block, attention_key in zip(self.attention_blocks, attention_keys):
            x = block(x, enable_dropout, key=attention_key)

        x = x[0]  # Select the CLS token.
        x = self.mlp(x)

        return x


# # Hyperparameters
# lr = 0.0001
# dropout_rate = 0.1
# beta1 = 0.9
# beta2 = 0.999
# batch_size = 64
# patch_size = 4
# num_patches = 64
# num_steps = 100000
# image_size = (32, 32, 3)
# embedding_dim = 512
# hidden_dim = 256
# num_heads = 8
# num_layers = 6
# height, width, channels = image_size
# num_classes = 10

import math
from collections.abc import Callable
from typing import Optional, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from einops import rearrange


class SinusoidalPosEmb(eqx.Module):
    emb: jax.Array

    def __init__(self, dim):
        half_dim = dim // 2
        emb = math.log(10000) / (half_dim - 1)
        self.emb = jnp.exp(jnp.arange(half_dim) * -emb)

    def __call__(self, x):
        emb = x * self.emb
        emb = jnp.concatenate((jnp.sin(emb), jnp.cos(emb)), axis=-1)
        return emb


class LinearTimeSelfAttention(eqx.Module):
    group_norm: eqx.nn.GroupNorm
    heads: int
    to_qkv: eqx.nn.Conv2d
    to_out: eqx.nn.Conv2d

    def __init__(
        self,
        dim,
        key,
        heads=4,
        dim_head=32,
    ):
        keys = jax.random.split(key, 2)
        self.group_norm = eqx.nn.GroupNorm(min(dim // 4, 32), dim)
        self.heads = heads
        hidden_dim = dim_head * heads
        self.to_qkv = eqx.nn.Conv2d(dim, hidden_dim * 3, 1, key=keys[0])
        self.to_out = eqx.nn.Conv2d(hidden_dim, dim, 1, key=keys[1])

    def __call__(self, x):
        c, h, w = x.shape
        x = self.group_norm(x)
        qkv = self.to_qkv(x)
        q, k, v = rearrange(
            qkv, "(qkv heads c) h w -> qkv heads c (h w)", heads=self.heads, qkv=3
        )
        k = jax.nn.softmax(k, axis=-1)
        context = jnp.einsum("hdn,hen->hde", k, v)
        out = jnp.einsum("hde,hdn->hen", context, q)
        out = rearrange(
            out, "heads c (h w) -> (heads c) h w", heads=self.heads, h=h, w=w
        )
        return self.to_out(out)


def upsample_2d(y, factor=2):
    C, H, W = y.shape
    y = jnp.reshape(y, [C, H, 1, W, 1])
    y = jnp.tile(y, [1, 1, factor, 1, factor])
    return jnp.reshape(y, [C, H * factor, W * factor])


def downsample_2d(y, factor=2):
    C, H, W = y.shape
    y = jnp.reshape(y, [C, H // factor, factor, W // factor, factor])
    return jnp.mean(y, axis=[2, 4])


def exact_zip(*args):
    _len = len(args[0])
    for arg in args:
        assert len(arg) == _len
    return zip(*args)


def key_split_allowing_none(key):
    if key is None:
        return key, None
    else:
        return jr.split(key)


class Residual(eqx.Module):
    fn: LinearTimeSelfAttention

    def __init__(self, fn):
        self.fn = fn

    def __call__(self, x, *args, **kwargs):
        return self.fn(x, *args, **kwargs) + x


class ResnetBlock(eqx.Module):
    dim_out: int
    is_biggan: bool
    up: bool
    down: bool
    dropout_rate: float
    time_emb_dim: int
    mlp_layers: list[Union[Callable, eqx.nn.Linear]]
    scaling: Union[None, Callable, eqx.nn.ConvTranspose2d, eqx.nn.Conv2d]
    block1_groupnorm: eqx.nn.GroupNorm
    block1_conv: eqx.nn.Conv2d
    block2_layers: list[
        Union[eqx.nn.GroupNorm, eqx.nn.Dropout, eqx.nn.Conv2d, Callable]
    ]
    res_conv: eqx.nn.Conv2d
    attn: Optional[Residual]

    def __init__(
        self,
        dim_in,
        dim_out,
        is_biggan,
        up,
        down,
        time_emb_dim,
        dropout_rate,
        is_attn,
        heads,
        dim_head,
        *,
        key,
    ):
        keys = jax.random.split(key, 7)
        self.dim_out = dim_out
        self.is_biggan = is_biggan
        self.up = up
        self.down = down
        self.dropout_rate = dropout_rate
        self.time_emb_dim = time_emb_dim

        self.mlp_layers = [
            jax.nn.silu,
            eqx.nn.Linear(time_emb_dim, dim_out, key=keys[0]),
        ]
        self.block1_groupnorm = eqx.nn.GroupNorm(min(dim_in // 4, 32), dim_in)
        self.block1_conv = eqx.nn.Conv2d(dim_in, dim_out, 3, padding=1, key=keys[1])
        self.block2_layers = [
            eqx.nn.GroupNorm(min(dim_out // 4, 32), dim_out),
            jax.nn.silu,
            eqx.nn.Dropout(dropout_rate),
            eqx.nn.Conv2d(dim_out, dim_out, 3, padding=1, key=keys[2]),
        ]

        assert not self.up or not self.down

        if is_biggan:
            if self.up:
                self.scaling = upsample_2d
            elif self.down:
                self.scaling = downsample_2d
            else:
                self.scaling = None
        else:
            if self.up:
                self.scaling = eqx.nn.ConvTranspose2d(
                    dim_in,
                    dim_in,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                    key=keys[3],
                )
            elif self.down:
                self.scaling = eqx.nn.Conv2d(
                    dim_in,
                    dim_in,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    key=keys[4],
                )
            else:
                self.scaling = None
        # For DDPM Yang use their own custom layer called NIN, which is
        # equivalent to a 1x1 conv
        self.res_conv = eqx.nn.Conv2d(dim_in, dim_out, kernel_size=1, key=keys[5])

        if is_attn:
            self.attn = Residual(
                LinearTimeSelfAttention(
                    dim_out,
                    heads=heads,
                    dim_head=dim_head,
                    key=keys[6],
                )
            )
        else:
            self.attn = None

    def __call__(self, x, *, key):
        C, _, _ = x.shape
        # In DDPM, each set of resblocks ends with an up/down sampling. In
        # biggan there is a final resblock after the up/downsampling. In this
        # code, the biggan approach is taken for both.
        # norm -> nonlinearity -> up/downsample -> conv follows Yang
        # https://github.dev/yang-song/score_sde/blob/main/models/layerspp.py
        h = jax.nn.silu(self.block1_groupnorm(x))
        if self.up or self.down:
            h = self.scaling(h)  # pyright: ignore
            x = self.scaling(x)  # pyright: ignore
        h = self.block1_conv(h)

        # for layer in self.mlp_layers:
        #     t = layer(t)
        # h = h + t[..., None, None]
        for layer in self.block2_layers:
            # Precisely 1 dropout layer in block2_layers which requires a key.
            if isinstance(layer, eqx.nn.Dropout):
                h = layer(h, key=key)
            else:
                h = layer(h)

        if C != self.dim_out or self.up or self.down:
            x = self.res_conv(x)

        out = (h + x) / jnp.sqrt(2)
        if self.attn is not None:
            out = self.attn(out)
        return out


class UNet(eqx.Module):
    mlp: eqx.nn.MLP
    first_conv: eqx.nn.Conv2d
    down_res_blocks: list[list[ResnetBlock]]
    mid_block1: ResnetBlock
    mid_block2: ResnetBlock
    ups_res_blocks: list[list[ResnetBlock]]
    final_conv_layers: list[Union[Callable, eqx.nn.LayerNorm, eqx.nn.Conv2d]]

    def __init__(
        self,
        data_shape: tuple[int, int, int],
        is_biggan: bool,
        dim_mults: list[int],
        hidden_size: int,
        out_dim: int,
        heads: int,
        dim_head: int,
        dropout_rate: float,
        num_res_blocks: int,
        attn_resolutions: list[int],
        *,
        key,
    ):
        key = jax.random.PRNGKey(key)
        keys = jax.random.split(key, 7)
        del key

        data_channels, in_height, in_width = data_shape

        dims = [hidden_size] + [hidden_size * m for m in dim_mults]
        in_out = list(exact_zip(dims[:-1], dims[1:]))

        self.mlp = eqx.nn.MLP(
            32,
            out_dim,
            4 * hidden_size,
            3,
            activation=jax.nn.relu,
            key=keys[0],
        )
        self.first_conv = eqx.nn.Conv2d(
            data_channels, hidden_size, kernel_size=3, padding=1, key=keys[1]
        )

        h, w = in_height, in_width
        self.down_res_blocks = []
        num_keys = len(in_out) * num_res_blocks - 1
        keys_resblock = jr.split(keys[2], num_keys)
        i = 0
        for ind, (dim_in, dim_out) in enumerate(in_out):
            if h in attn_resolutions and w in attn_resolutions:
                is_attn = True
            else:
                is_attn = False
            res_blocks = [
                ResnetBlock(
                    dim_in=dim_in,
                    dim_out=dim_out,
                    is_biggan=is_biggan,
                    up=False,
                    down=False,
                    time_emb_dim=hidden_size,
                    dropout_rate=dropout_rate,
                    is_attn=is_attn,
                    heads=heads,
                    dim_head=dim_head,
                    key=keys_resblock[i],
                )
            ]
            i += 1
            for _ in range(num_res_blocks - 2):
                res_blocks.append(
                    ResnetBlock(
                        dim_in=dim_out,
                        dim_out=dim_out,
                        is_biggan=is_biggan,
                        up=False,
                        down=False,
                        time_emb_dim=hidden_size,
                        dropout_rate=dropout_rate,
                        is_attn=is_attn,
                        heads=heads,
                        dim_head=dim_head,
                        key=keys_resblock[i],
                    )
                )
                i += 1
            if ind < (len(in_out) - 1):
                res_blocks.append(
                    ResnetBlock(
                        dim_in=dim_out,
                        dim_out=dim_out,
                        is_biggan=is_biggan,
                        up=False,
                        down=True,
                        time_emb_dim=hidden_size,
                        dropout_rate=dropout_rate,
                        is_attn=is_attn,
                        heads=heads,
                        dim_head=dim_head,
                        key=keys_resblock[i],
                    )
                )
                i += 1
                h, w = h // 2, w // 2
            self.down_res_blocks.append(res_blocks)
        assert i == num_keys

        mid_dim = dims[-1]
        self.mid_block1 = ResnetBlock(
            dim_in=mid_dim,
            dim_out=mid_dim,
            is_biggan=is_biggan,
            up=False,
            down=False,
            time_emb_dim=hidden_size,
            dropout_rate=dropout_rate,
            is_attn=True,
            heads=heads,
            dim_head=dim_head,
            key=keys[3],
        )
        self.mid_block2 = ResnetBlock(
            dim_in=mid_dim,
            dim_out=mid_dim,
            is_biggan=is_biggan,
            up=False,
            down=False,
            time_emb_dim=hidden_size,
            dropout_rate=dropout_rate,
            is_attn=False,
            heads=heads,
            dim_head=dim_head,
            key=keys[4],
        )

        self.ups_res_blocks = []
        num_keys = len(in_out) * (num_res_blocks + 1) - 1
        keys_resblock = jr.split(keys[5], num_keys)
        i = 0
        for ind, (dim_in, dim_out) in enumerate(reversed(in_out)):
            if h in attn_resolutions and w in attn_resolutions:
                is_attn = True
            else:
                is_attn = False
            res_blocks = []
            for _ in range(num_res_blocks - 1):
                res_blocks.append(
                    ResnetBlock(
                        dim_in=dim_out * 2,
                        dim_out=dim_out,
                        is_biggan=is_biggan,
                        up=False,
                        down=False,
                        time_emb_dim=hidden_size,
                        dropout_rate=dropout_rate,
                        is_attn=is_attn,
                        heads=heads,
                        dim_head=dim_head,
                        key=keys_resblock[i],
                    )
                )
                i += 1
            res_blocks.append(
                ResnetBlock(
                    dim_in=dim_out + dim_in,
                    dim_out=dim_in,
                    is_biggan=is_biggan,
                    up=False,
                    down=False,
                    time_emb_dim=hidden_size,
                    dropout_rate=dropout_rate,
                    is_attn=is_attn,
                    heads=heads,
                    dim_head=dim_head,
                    key=keys_resblock[i],
                )
            )
            i += 1
            if ind < (len(in_out) - 1):
                res_blocks.append(
                    ResnetBlock(
                        dim_in=dim_in,
                        dim_out=dim_in,
                        is_biggan=is_biggan,
                        up=True,
                        down=False,
                        time_emb_dim=hidden_size,
                        dropout_rate=dropout_rate,
                        is_attn=is_attn,
                        heads=heads,
                        dim_head=dim_head,
                        key=keys_resblock[i],
                    )
                )
                i += 1
                h, w = h * 2, w * 2

            self.ups_res_blocks.append(res_blocks)
        assert i == num_keys

        self.final_conv_layers = [
            eqx.nn.GroupNorm(min(hidden_size // 4, 32), hidden_size),
            jax.nn.silu,
            eqx.nn.Conv2d(hidden_size, data_channels, 1, key=keys[6]),
        ]

    def __call__(self, y, *, key=None):
        # t = self.time_pos_emb(t)
        # t = self.mlp(t)
        h = self.first_conv(y)
        hs = [h]
        for res_blocks in self.down_res_blocks:
            for res_block in res_blocks:
                key, subkey = key_split_allowing_none(key)
                h = res_block(h, key=subkey)
                hs.append(h)

        key, subkey = key_split_allowing_none(key)
        h = self.mid_block1(h, key=subkey)
        key, subkey = key_split_allowing_none(key)
        h = self.mid_block2(h, key=subkey)

        # for res_blocks in self.ups_res_blocks:
        #     for res_block in res_blocks:
        #         key, subkey = key_split_allowing_none(key)
        #         if res_block.up:
        #             h = res_block(h, key=subkey)
        #         else:
        #             try:
        #                 h = res_block(jnp.concatenate((h, hs.pop()), axis=0), key=subkey)
        #             except:
        #                 break

        flat = jnp.ravel(h)
        out = self.mlp(flat)
        return out

        # assert len(hs) == 0

        # for layer in self.final_conv_layers:
        #     h = layer(h)
        # return h
