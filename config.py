"""Configuration presets for Byte-JEPA v2."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ByteJEPAConfig:
    name: str
    d_model: int
    brain_layers: int
    num_heads: int
    ff_multiplier: float
    ngram_vocab_size: int
    patch_bytes: int
    max_patches: int
    batch_size: int
    learning_rate: float
    ema_decay: float
    vicreg_weight: float
    byte_loss_weight: float
    critic_loss_weight: float
    checkpoint_every: int
    checkpoint_dir: str = "/kaggle/working/checkpoints"

    @property
    def attention_every(self) -> int:
        """Use standard attention for one layer in every five."""
        return 5


DEBUG_50M = ByteJEPAConfig(
    name="DEBUG_50M",
    d_model=512,
    brain_layers=5,
    num_heads=8,
    ff_multiplier=4.0,
    ngram_vocab_size=16_384,
    patch_bytes=64,
    max_patches=32,
    batch_size=8,
    learning_rate=3e-4,
    ema_decay=0.996,
    vicreg_weight=0.1,
    byte_loss_weight=1.0,
    critic_loss_weight=0.1,
    checkpoint_every=100,
)


SCALE_2B = ByteJEPAConfig(
    name="SCALE_2B",
    d_model=2048,
    brain_layers=24,
    num_heads=16,
    ff_multiplier=2.5,
    ngram_vocab_size=8192,
    patch_bytes=128,
    max_patches=128,
    batch_size=8,
    learning_rate=1e-4,
    ema_decay=0.999,
    vicreg_weight=0.1,
    byte_loss_weight=1.0,
    critic_loss_weight=0.1,
    checkpoint_every=500,
)


PRESETS = {
    DEBUG_50M.name: DEBUG_50M,
    SCALE_2B.name: SCALE_2B,
}


def get_config(name: str) -> ByteJEPAConfig:
    """Return a named preset, with a useful error for misspelled names."""
    try:
        return PRESETS[name.upper()]
    except KeyError as exc:
        choices = ", ".join(PRESETS)
        raise ValueError(f"Unknown preset {name!r}; choose one of: {choices}") from exc
