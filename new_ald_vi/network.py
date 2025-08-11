import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

from jaxtyping import Array, Float
import distrax


class MLP(eqx.Module):
    layers: list
    output_scale: float
    use_stereographic_proj_norm: bool
    use_skip_connection: bool

    def __init__(
        self,
        *,
        layer_sizes: list[int],
        key: int,
        output_scale: float,
        use_stereographic_proj_norm: bool,
        use_skip_connection: bool,
    ):
        key = jr.key(key)
        self.layers = []
        for feat_in, feat_out in zip(layer_sizes[:-2], layer_sizes[1:-1]):
            key, subkey = jr.split(key)
            self.layers.append(
                eqx.nn.Sequential([
                    eqx.nn.Linear(feat_in, feat_out, key=subkey),
                    eqx.nn.LayerNorm(shape=(feat_out, )),
                    lambda x, key: jax.nn.relu(x),
                ])
            )

        key, subkey = jr.split(key)
        if use_stereographic_proj_norm:
            assert layer_sizes[-1] - 1 > 0
        self.layers.append(
            eqx.nn.Linear(layer_sizes[-2], 
                          layer_sizes[-1] - 1 
                          if use_stereographic_proj_norm 
                          else layer_sizes[-1], 
                          key=subkey)
        )
        self.output_scale = output_scale
        self.use_stereographic_proj_norm = use_stereographic_proj_norm
        self.use_skip_connection = use_skip_connection

    def stereographic_projection(self, x):
        norm_sq = (x ** 2).sum(axis=-1, keepdims=True)
        x = 2 * x / (1 + norm_sq)
        last_one = (1 - norm_sq) / (1 + norm_sq)
        return jnp.concat([x, last_one], axis=-1)

    def __call__(self, x, key):
        for i, layer in enumerate(self.layers):
            if not self.use_skip_connection:
                x = layer(x)
            else:
                if i < len(self.layers) - 1 and i > 0:
                    x = layer(x) + x
                else:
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
        key: jax.Array,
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
        *,
        in_dim: int,
        sequence_len: int,
        hidden_dim: int,
        num_heads: int,
        num_layers: int,
        num_classes: int,
        key: int,
        output_scale: float,
        use_stereographic_proj_norm: bool,
    ):
        key = jr.key(key)
        key1, key2 = jr.split(key, 2)
        self.linear1 = eqx.nn.Sequential([
            eqx.nn.Linear(in_dim, hidden_dim, key=key1),
            eqx.nn.LayerNorm((hidden_dim, )),
            lambda x, key: jax.nn.gelu(x),
            eqx.nn.Linear(hidden_dim, hidden_dim, key=key1),
            eqx.nn.LayerNorm((hidden_dim, )),
            lambda x, key: jax.nn.gelu(x),
        ])

        self.num_layers = num_layers
        self.sequence_len = sequence_len
        self.attention_blocks = [
            AttentionBlock(hidden_dim // self.sequence_len, 
                           hidden_dim // self.sequence_len, 
                           num_heads,  
                           key2)
            for _ in range(self.num_layers)
        ]

        if use_stereographic_proj_norm:
            assert num_classes - 1 > 0
        self.linear2 = eqx.nn.Sequential([
            eqx.nn.Linear(hidden_dim, hidden_dim, key=key1),
            eqx.nn.LayerNorm((hidden_dim, )),
            lambda x, key: jax.nn.gelu(x),
            eqx.nn.Linear(hidden_dim, 
                          num_classes - 1 
                          if use_stereographic_proj_norm 
                          else num_classes, 
                          key=key1),
        ])
        
        self.output_scale = output_scale
        self.use_stereographic_proj_norm = use_stereographic_proj_norm

    def stereographic_projection(self, x):
        norm_sq = (x ** 2).sum(axis=-1, keepdims=True)
        x = 2 * x / (1 + norm_sq)
        last_one = (1 - norm_sq) / (1 + norm_sq)
        return jnp.concat([x, last_one], axis=-1)

    def __call__(self, x, key: jax.Array):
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
                 *,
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

    # @eqx.filter_jit
    # def g(self, z, cond):
    #     x = z
    #     for m, l, s in zip(self.masks, 
    #                        self.loc_nets, 
    #                        self.scale_nets,
    #                        strict=True):
    #         m = jnp.array(m)
    #         x_ = x * m
    #         x_w_cond = jnp.concat([x_, cond], axis=-1)
    #         scale = s(x_w_cond) * (1 - m)
    #         loc = l(x_w_cond) * (1 - m)
    #         x = x_ + (1 - m) * (x * jnp.exp(scale) + loc)
    #     return x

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


class CNN(eqx.Module):
    layers: list

    def __init__(self,
                 *,
                 output_dim, 
                 key: jax.Array):
        keys = jr.split(key, 4)
        self.layers = [
            eqx.nn.Conv2d(1, 3, kernel_size=4, key=keys[0]),
            eqx.nn.MaxPool2d(kernel_size=2),
            jax.nn.relu,
            jnp.ravel,
            eqx.nn.Linear(144 * 3, output_dim, key=keys[1]),
        ]

    def __call__(self, x):
        assert x.ndim == 3
        assert x.shape[0] == 1
        assert x.shape[1] == 16
        assert x.shape[2] == 16
        for layer in self.layers:
            x = layer(x)
        return x


class MyImageTransformer(eqx.Module):
    cnn: eqx.Module
    sequence_len: int
    attention_blocks: list[AttentionBlock]
    output_linear: eqx.nn.Linear
    output_scale: float
    use_stereographic_proj_norm: bool

    def __init__(
        self,
        *,
        sequence_len: int,
        hidden_dim: int,
        num_heads: int,
        num_layers: int,
        num_classes: int,
        key: int,
        output_scale: float,
        use_stereographic_proj_norm: bool,
    ):
        key = jr.key(key)
        keys = jr.split(key, 3)
        self.cnn = CNN(output_dim=hidden_dim, key=keys[0])

        self.sequence_len = sequence_len
        self.attention_blocks = [
            AttentionBlock(hidden_dim // sequence_len, 
                           hidden_dim // sequence_len, 
                           num_heads, 
                           keys[1])
            for _ in range(num_layers)
        ]

        if use_stereographic_proj_norm:
            assert num_classes - 1 > 0
        self.output_linear = eqx.nn.Linear(hidden_dim, 
                                           num_classes - 1
                                           if use_stereographic_proj_norm
                                           else num_classes, 
                                           key=keys[2])
        
        self.output_scale = output_scale
        self.use_stereographic_proj_norm = use_stereographic_proj_norm

    def stereographic_projection(self, x):
        norm_sq = (x ** 2).sum(axis=-1, keepdims=True)
        x = 2 * x / (1 + norm_sq)
        last_one = (1 - norm_sq) / (1 + norm_sq)
        return jnp.concat([x, last_one], axis=-1)

    def __call__(self, x, key: jax.Array):
        x = self.cnn(x)
        x = x.reshape(self.sequence_len, -1)

        for block in self.attention_blocks:
            x = block(x)

        x = x.reshape(-1)
        x = self.output_linear(x)
        if self.use_stereographic_proj_norm:
            return self.stereographic_projection(x) * self.output_scale
        else:
            return x * self.output_scale


class SinkhornNetwork(eqx.Module):
    enc_sphere: eqx.nn.Sequential
    enc_loc: eqx.nn.Sequential
    sinkhorn_epsilon: float
    sinkhorn_n_iter: int

    def __init__(self,
                 *,
                 sphere_dim: int,
                 loc_dim: int,
                 hidden_dim: int,
                 sinkhorn_epsilon: float,
                 sinkhorn_n_iter: int,
                 key: int):
        key = jr.key(key)
        keys = jr.split(key, 8)
        self.enc_sphere = eqx.nn.Sequential([
            eqx.nn.Linear(sphere_dim, hidden_dim, key=keys[0]),
            lambda x, key: jax.nn.gelu(x),
            eqx.nn.Linear(hidden_dim, hidden_dim, key=keys[1]),
            lambda x, key: jax.nn.gelu(x),
            eqx.nn.Linear(hidden_dim, hidden_dim, key=keys[2]),
            lambda x, key: jax.nn.gelu(x),
            eqx.nn.Linear(hidden_dim, hidden_dim, key=keys[3])
        ])
        self.enc_loc = eqx.nn.Sequential([
            eqx.nn.Linear(loc_dim, hidden_dim, key=keys[4]),
            lambda x, key: jax.nn.gelu(x),
            eqx.nn.Linear(hidden_dim, hidden_dim, key=keys[5]),
            lambda x, key: jax.nn.gelu(x),
            eqx.nn.Linear(hidden_dim, hidden_dim, key=keys[6]),
            lambda x, key: jax.nn.gelu(x),
            eqx.nn.Linear(hidden_dim, hidden_dim, key=keys[7])
        ])
        self.sinkhorn_epsilon = sinkhorn_epsilon
        self.sinkhorn_n_iter = sinkhorn_n_iter

    @classmethod
    @eqx.filter_jit
    def pairwise_sqeuclidean(cls, A, B):
        # A: (N, h), B: (N, h) -> C: (N, N) with C[i,j] = ||A_i - B_j||^2
        a2 = jnp.sum(A * A, axis=1, keepdims=True)      # (N, 1)
        b2 = jnp.sum(B * B, axis=1, keepdims=True).T    # (1, N)
        return a2 + b2 - 2.0 * (A @ B.T)
    
    # @classmethod
    # @eqx.filter_jit
    # def sinkhorn(cls, C, epsilon, n_iter):
    #     """Log-domain stable Sinkhorn. Returns P ~ doubly-stochastic."""
    #     N = C.shape[0]
    #     logK = -C / epsilon
    #     f = jnp.zeros((N,), dtype=C.dtype)
    #     g = jnp.zeros((N,), dtype=C.dtype)
    #     log_unif = -jnp.log(jnp.asarray(N, dtype=C.dtype))
    #     def run_one_sinkhorn_iter(_, fg):
    #         f, g = fg
    #         f = log_unif - jax.scipy.special.logsumexp(logK + g[None, :], axis=1)
    #         g = log_unif - jax.scipy.special.logsumexp(logK + f[:, None], axis=0)
    #         return (f, g)
    #     f, g = jax.lax.fori_loop(0, n_iter, run_one_sinkhorn_iter, (f, g))
    #     logP = logK + f[:, None] + g[None, :]
    #     return logP
    
    @classmethod
    @eqx.filter_jit
    def sinkhorn(cls, C, epsilon, n_iter):
        """Log-domain stable Sinkhorn. Returns P ~ doubly-stochastic."""
        logC = -C / epsilon
        def run_one_sinkhorn_iter(i, logC):
            temp_logC = logC - jax.scipy.special.logsumexp(logC, axis=1, keepdims=True)
            return temp_logC - jax.scipy.special.logsumexp(temp_logC, axis=0, keepdims=True)
        logP = jax.lax.fori_loop(0, n_iter, run_one_sinkhorn_iter, logC)
        return logP
    
    def get_C(self, sphere_pts, loc_pts):
        A = jax.vmap(self.enc_sphere.__call__)(sphere_pts)  # (N, emb)
        B = jax.vmap(self.enc_loc.__call__)(loc_pts)        # (N, emb)
        # C = self.pairwise_sqeuclidean(A, B)   # (N, N)
        C = A @ B.T / (B.shape[1] ** 0.5)
        return C

    def __call__(self, sphere_pts, loc_pts, key: jax.Array):
        C = self.get_C(sphere_pts, loc_pts)
        logP = self.sinkhorn(C, epsilon=self.sinkhorn_epsilon, n_iter=self.sinkhorn_n_iter)
        return logP
