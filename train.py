"""Synthetic TPU v5e-8 training entry point for Byte-JEPA v2."""

from __future__ import annotations

import argparse
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
from flax import nnx
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from config import ByteJEPAConfig, get_config
from data_prep import pack_documents
from model import ByteJEPA, compute_losses


TRAINABLE_PARAMS = nnx.Param & nnx.Not(nnx.PathContains("target_encoder"))


def verify_tpu_v5e8(devices: list[Any] | None = None) -> None:
    """Require exactly eight TPU v5e devices before starting distributed work."""
    devices = list(jax.devices() if devices is None else devices)
    if len(devices) != 8:
        raise RuntimeError(
            f"Byte-JEPA v2 requires a TPU v5e-8 with exactly 8 devices; found {len(devices)}."
        )
    non_tpu = [device for device in devices if str(device.platform).lower() != "tpu"]
    if non_tpu:
        raise RuntimeError("All eight devices must use the TPU platform.")
    non_v5e = [
        device
        for device in devices
        if "v5e" not in str(getattr(device, "device_kind", "")).lower()
    ]
    if non_v5e:
        kinds = sorted({str(getattr(device, "device_kind", "unknown")) for device in devices})
        raise RuntimeError(f"Expected TPU v5e devices; detected device kinds: {kinds}.")


def make_mesh(devices: list[Any]) -> Mesh:
    if len(devices) != 8:
        raise ValueError(f"A (4, 2) data/model mesh needs 8 devices, got {len(devices)}.")
    return Mesh(np.asarray(devices, dtype=object).reshape(4, 2), ("data", "model"))


def synthetic_documents(batch_size: int, step: int) -> list[str]:
    """Generate deterministic React/JSX snippets for immediate shape testing."""
    documents = []
    for index in range(batch_size):
        color = f"#{(step * 7919 + index * 104729) % 0xFFFFFF:06x}"
        documents.append(
            "import React from 'react';\n"
            f"export function Card{index}() {{\n"
            f"  const accent = '{color}';\n"
            "  return <main className=\"mx-auto flex min-h-screen items-center "
            "justify-center bg-slate-950 p-8\">\n"
            "    <section style={{ borderColor: accent }} "
            "className=\"rounded-2xl border p-6 text-white shadow-xl\">\n"
            f"      <h1 className=\"text-2xl font-bold\">Byte-JEPA {step}</h1>\n"
            "      <button className=\"mt-4 rounded-lg bg-indigo-500 px-4 py-2 "
            "hover:bg-indigo-400\">Build interface</button>\n"
            "    </section>\n"
            "  </main>;\n"
            "}\n"
        )
    return documents


def create_batch(
    config: ByteJEPAConfig,
    mesh: Mesh,
    step: int,
) -> dict[str, jax.Array]:
    packed = pack_documents(
        synthetic_documents(config.batch_size, step),
        max_patches=config.max_patches,
        max_bytes_per_patch=config.patch_bytes,
    )
    sharding = NamedSharding(mesh, PartitionSpec("data", None, None))
    return {
        name: jax.device_put(jnp.asarray(value), sharding)
        for name, value in packed.items()
    }


def verify_batch_sharding(
    batch: dict[str, jax.Array],
    config: ByteJEPAConfig,
    model: ByteJEPA,
) -> None:
    expected_spec = PartitionSpec("data", None, None)
    for name, value in batch.items():
        if value.ndim != 3 or value.sharding.spec != expected_spec:
            raise RuntimeError(
                f"{name} must be rank 3 with PartitionSpec('data', None, None); "
                f"got shape {value.shape} and sharding {value.sharding}."
            )
        if value.shape[0] % 4:
            raise RuntimeError(f"{name} batch size must be divisible by 4 data shards.")
    if config.d_model % 2 or config.num_heads % 2:
        raise RuntimeError("d_model and num_heads must divide evenly over 2 model shards.")
    dense_kernel = model.context_encoder.local_encoder.input_projection.kernel
    embedding = model.context_encoder.local_encoder.byte_embedding.embedding
    if dense_kernel.sharding.spec != PartitionSpec("model", None):
        raise RuntimeError(
            f"Dense kernel is not tensor-sharded as expected: {dense_kernel.sharding}."
        )
    if embedding.sharding.spec != PartitionSpec(None, "model"):
        raise RuntimeError(
            f"Embedding features are not tensor-sharded as expected: {embedding.sharding}."
        )
    print(
        "Verified batch sharding:",
        batch["patches"].sharding,
        "| mesh axes: data=4, model=2",
    )
    print(
        "Verified parameter sharding:",
        dense_kernel.sharding,
        embedding.sharding,
    )


def shard_model_parameters(model: ByteJEPA, mesh: Mesh) -> None:
    state = nnx.state(model)
    shardings = nnx.get_named_sharding(state, mesh)
    sharded_state = jax.tree.map(
        lambda value, sharding: jax.device_put(value, sharding),
        state,
        shardings,
    )
    nnx.update(model, sharded_state)


def make_train_step(config: ByteJEPAConfig):
    @nnx.jit(donate_argnums=(0, 1))
    def train_step(
        model: ByteJEPA,
        optimizer: nnx.Optimizer,
        batch: dict[str, jax.Array],
    ) -> dict[str, jax.Array]:
        def loss_fn(current_model: ByteJEPA):
            outputs = current_model(
                batch["patches"],
                batch["patch_mask"],
                batch["byte_mask"],
                batch["decoder_inputs"],
            )
            return compute_losses(outputs, batch, config)

        (loss, metrics), gradients = nnx.value_and_grad(
            loss_fn,
            argnums=nnx.DiffState(0, TRAINABLE_PARAMS),
            has_aux=True,
        )(model)
        optimizer.update(model, gradients)
        model.update_target_encoder(config.ema_decay)
        metrics["loss"] = loss
        return metrics

    return train_step


def save_or_restore(
    manager: ocp.CheckpointManager,
    model: ByteJEPA,
    optimizer: nnx.Optimizer,
) -> int:
    latest = manager.latest_step()
    if latest is None:
        return 0
    state = {
        "model": nnx.state(model),
        "optimizer": nnx.state(optimizer),
    }
    restored = manager.restore(
        latest,
        args=ocp.args.StandardRestore(item=state),
    )
    nnx.update(model, restored["model"])
    nnx.update(optimizer, restored["optimizer"])
    print(f"Restored training state from step {latest}.")
    return int(latest)


def run_training(config: ByteJEPAConfig, steps: int, seed: int = 0) -> None:
    devices = list(jax.devices())
    verify_tpu_v5e8(devices)
    mesh = make_mesh(devices)
    if config.batch_size % 4:
        raise ValueError("The configured batch size must be divisible by the 4-way data mesh.")

    options = ocp.CheckpointManagerOptions(max_to_keep=3, create=True)
    manager = ocp.CheckpointManager(config.checkpoint_dir, options=options)
    if hasattr(nnx, "use_eager_sharding"):
        nnx.use_eager_sharding(True)
    mesh_context = jax.set_mesh(mesh) if hasattr(jax, "set_mesh") else mesh
    with mesh_context:
        model = ByteJEPA(config, seed=seed)
        shard_model_parameters(model, mesh)
        optimizer = nnx.Optimizer(
            model,
            optax.adamw(config.learning_rate, weight_decay=0.0),
            wrt=TRAINABLE_PARAMS,
        )
        start_step = save_or_restore(manager, model, optimizer)
        train_step = make_train_step(config)

        for step in range(start_step, steps):
            batch = create_batch(config, mesh, step)
            if step == start_step:
                verify_batch_sharding(batch, config, model)
            start = time.perf_counter()
            metrics = train_step(model, optimizer, batch)
            jax.block_until_ready(metrics["loss"])
            elapsed = time.perf_counter() - start
            if step == start_step or (step + 1) % 10 == 0:
                values = jax.device_get(metrics)
                summary = " ".join(
                    f"{name}={float(value):.4f}"
                    for name, value in values.items()
                )
                print(f"step={step + 1} seconds={elapsed:.3f} {summary}")
            completed_step = step + 1
            if completed_step % config.checkpoint_every == 0:
                manager.save(
                    completed_step,
                    args=ocp.args.StandardSave(
                        item={
                            "model": nnx.state(model),
                            "optimizer": nnx.state(optimizer),
                        }
                    ),
                )
                manager.wait_until_finished()
                print(f"Saved checkpoint at step {completed_step}.")

        if steps > start_step and steps % config.checkpoint_every:
            manager.save(
                steps,
                args=ocp.args.StandardSave(
                    item={
                        "model": nnx.state(model),
                        "optimizer": nnx.state(optimizer),
                    }
                ),
            )
            manager.wait_until_finished()
            print(f"Saved final checkpoint at step {steps}.")
    manager.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preset",
        choices=("DEBUG_50M", "SCALE_2B"),
        default="DEBUG_50M",
    )
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    config = get_config(args.preset)
    run_training(config, args.steps, args.seed)


if __name__ == "__main__":
    main()
