"""Stable derivation of independent deterministic simulator random streams."""

from hashlib import sha256


def derive_seed(master_seed: int | None, stream: str) -> int | None:
    """Derive a stable 64-bit seed for one named stream."""
    if master_seed is None:
        return None
    digest = sha256(f"{master_seed}:{stream}".encode()).digest()
    return int.from_bytes(digest[:8], "big")
