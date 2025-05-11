import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

from jaxtyping import Array, Float, PRNGKeyArray
import distrax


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

    def __call__(self, x, key):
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
        key: PRNGKeyArray,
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
