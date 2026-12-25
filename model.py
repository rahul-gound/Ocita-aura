"""Byte encoder, JEPA world model, and skip-connected byte decoder."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from flax import linen as nn
from flax import nnx

from config import ByteJEPAConfig
from data_prep import BOS_ID, PAD_ID, VOCAB_SIZE


COMPUTE_DTYPE = jnp.bfloat16
PARAM_DTYPE = jnp.float32


def _partitioned(initializer: Any, spec: tuple[str | None, ...]) -> Any:
    return nnx.with_partitioning(initializer, spec)


def _linear(
    input_features: int,
    output_features: int,
    rngs: nnx.Rngs,
    *,
    use_bias: bool = True,
) -> nnx.Linear:
    return nnx.Linear(
        input_features,
        output_features,
        use_bias=use_bias,
        dtype=COMPUTE_DTYPE,
        param_dtype=PARAM_DTYPE,
        kernel_init=_partitioned(nn.initializers.lecun_normal(), ("model", None)),
        bias_init=_partitioned(nn.initializers.zeros_init(), (None,)),
        rngs=rngs,
    )


class RMSNorm(nnx.Module):
    def __init__(self, features: int):
        self.scale = nnx.Param(
            _partitioned(nn.initializers.ones_init(), ("model",))(
                jax.random.key(0), (features,), PARAM_DTYPE
            )
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        x32 = x.astype(jnp.float32)
        normalized = x32 * jax.lax.rsqrt(jnp.mean(jnp.square(x32), axis=-1, keepdims=True) + 1e-6)
        return (normalized * self.scale.value).astype(COMPUTE_DTYPE)


class GatedPatchConvolution(nnx.Module):
    """A full-channel gated convolution with work linear in patch length."""

    def __init__(
        self,
        features: int,
        rngs: nnx.Rngs,
        kernel_size: int = 3,
        causal: bool = False,
    ):
        self.kernel_size = kernel_size
        self.causal = causal
        key = rngs.params()
        initializer = _partitioned(
            nn.initializers.lecun_normal(), (None, "model", None)
        )
        self.kernel = nnx.Param(
            initializer(key, (kernel_size, features, 2 * features), PARAM_DTYPE)
        )
        self.bias = nnx.Param(
            _partitioned(nn.initializers.zeros_init(), (None,))(
                rngs.params(), (2 * features,), PARAM_DTYPE
            )
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        kernel = self.kernel.value.astype(x.dtype)
        bias = self.bias.value.astype(x.dtype)
        if self.causal:
            x = jnp.pad(x, ((0, 0), (self.kernel_size - 1, 0), (0, 0)))
        convolved = jax.lax.conv_general_dilated(
            x,
            kernel,
            window_strides=(1,),
            padding="VALID" if self.causal else "SAME",
            dimension_numbers=("NWC", "WIO", "NWC"),
        )
        candidate, gate = jnp.split(convolved + bias, 2, axis=-1)
        return jnp.tanh(candidate) * jax.nn.sigmoid(gate)


def _hash_ngram_ids(tokens: jax.Array, ngram_vocab_size: int) -> jax.Array:
    """Hash unigram, bigram, and trigram prefixes into a fixed-size table."""
    length = tokens.shape[-1]
    positions = jnp.arange(length, dtype=jnp.int32)
    result = []
    for ngram_size in (1, 2, 3):
        value = jnp.full_like(tokens, ngram_size)
        for offset in range(ngram_size):
            if offset == 0:
                shifted = tokens
            elif offset < length:
                shifted = jnp.concatenate(
                    (
                        jnp.full(tokens.shape[:-1] + (offset,), PAD_ID, dtype=tokens.dtype),
                        tokens[..., :-offset],
                    ),
                    axis=-1,
                )
            else:
                shifted = jnp.full_like(tokens, PAD_ID)
            value = value * jnp.int32(16_777_619) ^ shifted.astype(jnp.int32)
        valid = positions >= ngram_size - 1
        result.append(jnp.mod(value, ngram_vocab_size) * valid)
    return jnp.stack(result, axis=-1)


class LocalByteEncoder(nnx.Module):
    """Byte and hashed n-gram embedding followed by gated local mixing."""

    def __init__(self, config: ByteJEPAConfig, rngs: nnx.Rngs):
        self.byte_embedding = nnx.Embed(
            VOCAB_SIZE,
            config.d_model,
            dtype=COMPUTE_DTYPE,
            param_dtype=PARAM_DTYPE,
            embedding_init=_partitioned(nn.initializers.normal(0.02), (None, "model")),
            rngs=rngs,
        )
        self.ngram_embedding = nnx.Embed(
            config.ngram_vocab_size,
            config.d_model,
            dtype=COMPUTE_DTYPE,
            param_dtype=PARAM_DTYPE,
            embedding_init=_partitioned(nn.initializers.normal(0.02), (None, "model")),
            rngs=rngs,
        )
        self.ngram_vocab_size = config.ngram_vocab_size
        self.input_projection = _linear(config.d_model, config.d_model, rngs)
        self.local_convolution = GatedPatchConvolution(config.d_model, rngs)
        self.output_projection = _linear(config.d_model, config.d_model, rngs)
        self.norm = RMSNorm(config.d_model)

    def __call__(
        self, patches: jax.Array, byte_mask: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        batch_size, patch_count, patch_length = patches.shape
        flat_tokens = patches.reshape(batch_size * patch_count, patch_length)
        flat_mask = byte_mask.reshape(batch_size * patch_count, patch_length)
        ngram_ids = _hash_ngram_ids(flat_tokens, self.ngram_vocab_size)
        byte_features = self.byte_embedding(flat_tokens)
        ngram_features = self.ngram_embedding(ngram_ids).sum(axis=-2)
        features = self.input_projection(byte_features + ngram_features)
        features = features * flat_mask[..., None].astype(features.dtype)
        features = features + self.local_convolution(features)
        skips = self.output_projection(self.norm(features))
        skips = skips * flat_mask[..., None].astype(skips.dtype)
        denominator = jnp.maximum(flat_mask.sum(axis=-1, keepdims=True), 1)
        pooled = skips.astype(jnp.float32).sum(axis=1) / denominator
        pooled = pooled.reshape(batch_size, patch_count, -1).astype(COMPUTE_DTYPE)
        return pooled, skips.reshape(batch_size, patch_count, patch_length, -1)


class GatedRecurrentMixer(nnx.Module):
    def __init__(self, features: int, rngs: nnx.Rngs):
        self.gates = _linear(features, 3 * features, rngs)

    @nnx.remat
    def __call__(self, x: jax.Array, patch_mask: jax.Array) -> jax.Array:
        candidate, input_gate, forget_gate = jnp.split(self.gates(x), 3, axis=-1)
        candidate = jnp.tanh(candidate)
        input_gate = jax.nn.sigmoid(input_gate)
        forget_gate = jax.nn.sigmoid(forget_gate)

        def scan_step(cell: jax.Array, values: tuple[jax.Array, jax.Array]):
            candidate_t, gates_t = values
            input_t, forget_t = jnp.split(gates_t, 2, axis=-1)
            next_cell = input_t * candidate_t + forget_t * cell
            return next_cell, jnp.tanh(next_cell)

        gates = jnp.concatenate((input_gate, forget_gate), axis=-1)
        initial_cell = jnp.zeros((x.shape[0], x.shape[-1]), dtype=x.dtype)
        _, outputs = jax.lax.scan(
            scan_step,
            initial_cell,
            (jnp.swapaxes(candidate, 0, 1), jnp.swapaxes(gates, 0, 1)),
        )
        outputs = jnp.swapaxes(outputs, 0, 1)
        return outputs * patch_mask[..., None].astype(outputs.dtype)


class MultiHeadSelfAttention(nnx.Module):
    def __init__(self, features: int, num_heads: int, rngs: nnx.Rngs):
        self.num_heads = num_heads
        self.head_dim = features // num_heads
        self.qkv = _linear(features, 3 * features, rngs)
        self.output = _linear(features, features, rngs)

    def __call__(self, x: jax.Array, patch_mask: jax.Array) -> jax.Array:
        batch_size, length, features = x.shape
        qkv = self.qkv(x).reshape(batch_size, length, 3, self.num_heads, self.head_dim)
        query, key, value = (
            jnp.transpose(item.squeeze(2), (0, 2, 1, 3))
            for item in jnp.split(qkv, 3, axis=2)
        )
        scores = jnp.einsum("bhqd,bhkd->bhqk", query, key) / jnp.sqrt(self.head_dim)
        scores = jnp.where(patch_mask[:, None, None, :], scores, jnp.finfo(scores.dtype).min)
        weights = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(value.dtype)
        attended = jnp.einsum("bhqk,bhkd->bhqd", weights, value)
        attended = jnp.transpose(attended, (0, 2, 1, 3)).reshape(batch_size, length, features)
        return self.output(attended)


class BrainBlock(nnx.Module):
    def __init__(
        self,
        config: ByteJEPAConfig,
        rngs: nnx.Rngs,
        use_attention: bool,
    ):
        self.norm_mixer = RMSNorm(config.d_model)
        if use_attention:
            self.mixer = MultiHeadSelfAttention(config.d_model, config.num_heads, rngs)
        else:
            self.mixer = GatedRecurrentMixer(config.d_model, rngs)
        self.norm_mlp = RMSNorm(config.d_model)
        hidden_features = int(config.d_model * config.ff_multiplier)
        self.mlp_in = _linear(config.d_model, hidden_features, rngs)
        self.mlp_gate = _linear(config.d_model, hidden_features, rngs)
        self.mlp_out = _linear(hidden_features, config.d_model, rngs)

    def __call__(self, x: jax.Array, patch_mask: jax.Array) -> jax.Array:
        mixed = self.mixer(self.norm_mixer(x), patch_mask)
        x = x + mixed
        hidden = jax.nn.gelu(self.mlp_in(self.norm_mlp(x))) * jax.nn.sigmoid(
            self.mlp_gate(self.norm_mlp(x))
        )
        x = x + self.mlp_out(hidden)
        return x * patch_mask[..., None].astype(x.dtype)


class JEPAEncoder(nnx.Module):
    def __init__(self, config: ByteJEPAConfig, rngs: nnx.Rngs):
        self.local_encoder = LocalByteEncoder(config, rngs)
        self.blocks = nnx.List([
            BrainBlock(
                config,
                rngs,
                use_attention=(index + 1) % config.attention_every == 0,
            )
            for index in range(config.brain_layers)
        ])
        self.output_norm = RMSNorm(config.d_model)

    def __call__(
        self,
        patches: jax.Array,
        patch_mask: jax.Array,
        byte_mask: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        states, skip_features = self.local_encoder(patches, byte_mask)
        for block in self.blocks:
            states = block(states, patch_mask)
        return self.output_norm(states), skip_features


class LatentPredictor(nnx.Module):
    def __init__(self, config: ByteJEPAConfig, rngs: nnx.Rngs):
        hidden_features = int(config.d_model * config.ff_multiplier)
        self.norm = RMSNorm(config.d_model)
        self.input_projection = _linear(config.d_model, hidden_features, rngs)
        self.gate_projection = _linear(config.d_model, hidden_features, rngs)
        self.output_projection = _linear(hidden_features, config.d_model, rngs)

    def __call__(self, states: jax.Array, patch_mask: jax.Array) -> jax.Array:
        normalized = self.norm(states)
        hidden = jax.nn.gelu(self.input_projection(normalized)) * jax.nn.sigmoid(
            self.gate_projection(normalized)
        )
        return self.output_projection(hidden) * patch_mask[..., None].astype(hidden.dtype)


class ByteDecoder(nnx.Module):
    """Cross-attend to predicted patch latents and byte-level encoder skips."""

    def __init__(self, config: ByteJEPAConfig, rngs: nnx.Rngs):
        self.num_heads = config.num_heads
        self.head_dim = config.d_model // config.num_heads
        self.byte_embedding = nnx.Embed(
            VOCAB_SIZE,
            config.d_model,
            dtype=COMPUTE_DTYPE,
            param_dtype=PARAM_DTYPE,
            embedding_init=_partitioned(nn.initializers.normal(0.02), (None, "model")),
            rngs=rngs,
        )
        self.position_embedding = nnx.Embed(
            config.patch_bytes,
            config.d_model,
            dtype=COMPUTE_DTYPE,
            param_dtype=PARAM_DTYPE,
            embedding_init=_partitioned(nn.initializers.normal(0.02), (None, "model")),
            rngs=rngs,
        )
        self.decoder_convolution = GatedPatchConvolution(
            config.d_model, rngs, causal=True
        )
        self.query_norm = RMSNorm(config.d_model)
        self.context_norm = RMSNorm(config.d_model)
        self.query_projection = _linear(config.d_model, config.d_model, rngs)
        self.key_value_projection = _linear(config.d_model, 2 * config.d_model, rngs)
        self.cross_output = _linear(config.d_model, config.d_model, rngs)
        self.mlp_norm = RMSNorm(config.d_model)
        hidden_features = int(config.d_model * config.ff_multiplier)
        self.mlp_in = _linear(config.d_model, hidden_features, rngs)
        self.mlp_gate = _linear(config.d_model, hidden_features, rngs)
        self.mlp_out = _linear(hidden_features, config.d_model, rngs)
        self.byte_output = _linear(config.d_model, VOCAB_SIZE, rngs)

    def __call__(
        self,
        predicted_latents: jax.Array,
        skip_features: jax.Array,
        decoder_inputs: jax.Array,
        byte_mask: jax.Array,
    ) -> jax.Array:
        batch_size, patch_count, patch_length = decoder_inputs.shape
        token_features = self.byte_embedding(decoder_inputs)
        positions = jnp.arange(patch_length, dtype=jnp.int32)
        token_features = token_features + self.position_embedding(positions)[None, None, :, :]
        queries = self.query_projection(self.query_norm(token_features))
        plan = predicted_latents[:, :, None, :]
        cross_context = jnp.concatenate((plan, skip_features), axis=2)
        key_value = self.key_value_projection(self.context_norm(cross_context))
        keys, values = jnp.split(key_value, 2, axis=-1)
        queries = queries.reshape(
            batch_size, patch_count, patch_length, self.num_heads, self.head_dim
        )
        keys = keys.reshape(
            batch_size, patch_count, patch_length + 1, self.num_heads, self.head_dim
        )
        values = values.reshape(
            batch_size, patch_count, patch_length + 1, self.num_heads, self.head_dim
        )
        queries = jnp.transpose(queries, (0, 1, 3, 2, 4))
        keys = jnp.transpose(keys, (0, 1, 3, 2, 4))
        values = jnp.transpose(values, (0, 1, 3, 2, 4))
        attention = jnp.einsum("bphqd,bphkd->bphqk", queries, keys)
        attention = attention / jnp.sqrt(self.head_dim)
        context_mask = jnp.concatenate(
            (jnp.ones(byte_mask.shape[:2] + (1,), dtype=jnp.bool_), byte_mask), axis=-1
        )
        attention = jnp.where(
            context_mask[:, :, None, None, :],
            attention,
            jnp.finfo(attention.dtype).min,
        )
        weights = jax.nn.softmax(attention.astype(jnp.float32), axis=-1).astype(values.dtype)
        attended = jnp.einsum("bphqk,bphkd->bphqd", weights, values)
        attended = jnp.transpose(attended, (0, 1, 3, 2, 4)).reshape(
            batch_size, patch_count, patch_length, -1
        )
        decoded = token_features + self.cross_output(attended)
        local_context = self.decoder_convolution(
            decoded.reshape(batch_size * patch_count, patch_length, -1)
        ).reshape(batch_size, patch_count, patch_length, -1)
        decoded = decoded + local_context
        normalized = self.mlp_norm(decoded)
        hidden = jax.nn.gelu(self.mlp_in(normalized)) * jax.nn.sigmoid(
            self.mlp_gate(normalized)
        )
        decoded = decoded + self.mlp_out(hidden)
        return self.byte_output(decoded)


class CostCritic(nnx.Module):
    def __init__(self, config: ByteJEPAConfig, rngs: nnx.Rngs):
        self.hidden = _linear(config.d_model, config.d_model // 2, rngs)
        self.output = _linear(config.d_model // 2, 1, rngs)

    def __call__(self, predicted_latents: jax.Array) -> jax.Array:
        return self.output(jax.nn.gelu(self.hidden(predicted_latents))).squeeze(-1)


class ByteJEPA(nnx.Module):
    def __init__(self, config: ByteJEPAConfig, seed: int = 0):
        rngs = nnx.Rngs(seed)
        self.context_encoder = JEPAEncoder(config, rngs)
        self.target_encoder = nnx.clone(self.context_encoder)
        self.predictor = LatentPredictor(config, rngs)
        self.decoder = ByteDecoder(config, rngs)
        self.critic = CostCritic(config, rngs)

    def __call__(
        self,
        patches: jax.Array,
        patch_mask: jax.Array,
        byte_mask: jax.Array,
        decoder_inputs: jax.Array,
    ) -> dict[str, jax.Array]:
        prediction_mask = patch_mask & (
            jnp.arange(patches.shape[1], dtype=jnp.int32)[None, :] % 5 == 0
        )
        visible_byte_mask = byte_mask & ~prediction_mask[..., None]
        context_patches = jnp.where(
            prediction_mask[..., None], PAD_ID, patches
        )
        context_latents, skip_features = self.context_encoder(
            context_patches, patch_mask, visible_byte_mask
        )
        target_latents, _ = self.target_encoder(patches, patch_mask, byte_mask)
        target_latents = jax.lax.stop_gradient(target_latents)
        predicted_latents = self.predictor(context_latents, patch_mask)
        byte_logits = self.decoder(
            predicted_latents, skip_features, decoder_inputs, visible_byte_mask
        )
        return {
            "context_latents": context_latents,
            "target_latents": target_latents,
            "predicted_latents": predicted_latents,
            "prediction_mask": prediction_mask,
            "byte_logits": byte_logits,
            "cost_scores": self.critic(predicted_latents),
        }

    def update_target_encoder(self, momentum: float) -> None:
        """EMA-update target parameters after each optimizer step."""
        online = nnx.state(self.context_encoder, nnx.Param)
        target = nnx.state(self.target_encoder, nnx.Param)
        updated = jax.tree.map(
            lambda target_value, online_value: momentum * target_value
            + (1.0 - momentum) * online_value,
            target,
            online,
        )
        nnx.update(self.target_encoder, updated)


def vicreg_loss(
    representations: jax.Array,
    patch_mask: jax.Array,
    variance_target: float = 1.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute VICReg variance and covariance penalties over valid patches."""
    values = representations.astype(jnp.float32).reshape(-1, representations.shape[-1])
    weights = patch_mask.astype(jnp.float32).reshape(-1, 1)
    count = jnp.maximum(weights.sum(), 1.0)
    mean = (values * weights).sum(axis=0, keepdims=True) / count
    centered = (values - mean) * weights
    variance = jnp.sum(jnp.square(centered), axis=0) / count
    standard_deviation = jnp.sqrt(variance + 1e-4)
    variance_loss = jnp.mean(jax.nn.relu(variance_target - standard_deviation) ** 2)
    covariance = centered.T @ centered / jnp.maximum(count - 1.0, 1.0)
    covariance = covariance - jnp.diag(jnp.diag(covariance))
    covariance_loss = jnp.sum(jnp.square(covariance)) / representations.shape[-1]
    return variance_loss + covariance_loss, variance_loss, covariance_loss


def compute_losses(
    outputs: dict[str, jax.Array],
    batch: dict[str, jax.Array],
    config: ByteJEPAConfig,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    mask = outputs["prediction_mask"].astype(jnp.float32)
    predicted = outputs["predicted_latents"].astype(jnp.float32)
    target = outputs["target_latents"].astype(jnp.float32)
    per_patch_l2 = jnp.mean(jnp.square(predicted - target), axis=-1)
    l2_loss = (per_patch_l2 * mask).sum() / jnp.maximum(mask.sum(), 1.0)
    cosine = jnp.sum(predicted * target, axis=-1) / (
        jnp.linalg.norm(predicted, axis=-1) * jnp.linalg.norm(target, axis=-1) + 1e-6
    )
    cosine_loss = ((1.0 - cosine) * mask).sum() / jnp.maximum(mask.sum(), 1.0)
    latent_loss = l2_loss + cosine_loss

    regularization, variance_loss, covariance_loss = vicreg_loss(
        outputs["context_latents"], batch["patch_mask"]
    )
    token_targets = batch["decoder_targets"]
    token_mask = batch["decoder_mask"].astype(jnp.float32)
    log_probabilities = jax.nn.log_softmax(
        outputs["byte_logits"].astype(jnp.float32), axis=-1
    )
    token_losses = -jnp.take_along_axis(
        log_probabilities, token_targets[..., None], axis=-1
    ).squeeze(-1)
    byte_loss = (token_losses * token_mask).sum() / jnp.maximum(token_mask.sum(), 1.0)

    critic_targets = jax.lax.stop_gradient(jnp.sqrt(per_patch_l2 + 1e-6))
    critic_losses = jnp.square(outputs["cost_scores"].astype(jnp.float32) - critic_targets)
    critic_loss = (critic_losses * mask).sum() / jnp.maximum(mask.sum(), 1.0)
    total = (
        latent_loss
        + config.vicreg_weight * regularization
        + config.byte_loss_weight * byte_loss
        + config.critic_loss_weight * critic_loss
    )
    return total, {
        "loss": total,
        "latent_loss": latent_loss,
        "l2_loss": l2_loss,
        "cosine_loss": cosine_loss,
        "vicreg_loss": regularization,
        "variance_loss": variance_loss,
        "covariance_loss": covariance_loss,
        "byte_loss": byte_loss,
        "critic_loss": critic_loss,
    }


__all__ = ["ByteJEPA", "compute_losses", "vicreg_loss"]
