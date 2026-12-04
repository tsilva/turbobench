"""Immutable workload profiles and deterministic semantic action streams."""

from __future__ import annotations

import base64
import hashlib
from copy import deepcopy
from typing import Any

import numpy as np

from turbobench.model import Profile
from turbobench.profile_config import get_profile_document, load_profile_documents
from turbobench.util import canonical_json_hash

MARIO_ROM_SHA256 = "f61548fdf1670cffefcc4f0b7bdcdd9eaba0c226e3b74f8666071496988248de"
MARIO_PROMO_RAW_ACTION_SHA256 = "544c08230ff5104f90d8cfca930bb0f4c961ac7ddfce02e34df93735b788f805"
MARIO_PROMO_PACKED_SHA256 = "5a3f60229d88d8d0cbd72c89c149a4304bea463688fe749dab6aa34a87a791e5"
MARIO_PROMO_ACTION_COUNT = 1_986
MARIO_BUTTON_ORDER = ("B", None, "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A")
BREAKOUT_RGB_TRANSPORT_CONVERSION = "stable-retro-bgr-rgb565-to-canonical-stella-rgb"

# Imported once from the verified isolated GymRec replay. The unpacked 1,986x9
# bytes hash to MARIO_PROMO_RAW_ACTION_SHA256; no GymRec/Hugging Face access is
# required to replay it.
_MARIO_PROMO_PACKED = "gcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDAAAAAAgUCgUCgUCgUCgUCgUCgcDgcDgcDgcDgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCAYDAYDAYDAYDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgUCgUCAAAAAAgcDgcDgcDgcDgcDgcDgUCgUCgUCgUCgUCgUCgUCgUCgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDAAAAAAAQCAQCgcDgcDgcDgcDgcDgcDgUCgUCgUCgUCgcDgcDgUCgUCAgEAgEAgEAgEAgEAgEgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDAAAAAAgUCgUCgUCgUCgcDgcDgcDgcDgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCAYDAYDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDAQCAQCAQCAQCgcDgcDgcDgcDgcDgcDgUCgUCgUCgUCgUCgUCgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDAYDAYDgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgcDgcDgcDgcDgcDgcDgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCAIBAIBgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCAYDAYDAYDAYDAYDAYDAYDAYDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDAQCAQCAgEAgEAgEAgEgcDgcDAQCAQCAQCAQCAYDAYDAYDAYDAYDAYDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgUCgUCgUCgUCgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDAYDAYDAQCAQCAQCAQCAgEAgEgcDgcDAQCAQCAQCAQCAYDAYDAYDAYDAYDAYDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgUCgUCgUCgUCgcDgcDgcDgcDgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgUCgUCgUCgUCAIBAIBAYDAYDgcDgcDgcDgcDgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDAAAAAAAIBAIBAgEAgEAgEAgEgcDgcDgcDgcDAYDAYDgcDgcDAAAAAAAAAAAAAAAAAAAYDAYDgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgcDgUCgUCgUCgUCgUCgUCgcDgcDgcDgcDAgEAgEAgEAgEgUCgUCgUCgUCgUCgUCgUCgUCAgEAgEgUCgUCgUCgUCgUCgUCgUCgUCAgEAgEAgEAgEgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCgUCAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAQCAQCgcDgcDgcDgcDgcDgcDAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAQCAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEAgEA"


_PROFILE_DOCUMENTS = load_profile_documents()
PROFILES: dict[str, Profile] = {
    profile_id: document.profile for profile_id, document in _PROFILE_DOCUMENTS.items()
}


def allowed_representation_conversion(profile: Profile) -> str:
    return profile.allowed_representation_conversion


def get_profile(profile_id: str) -> Profile:
    try:
        return PROFILES[profile_id]
    except KeyError as exc:
        raise ValueError(f"unknown profile {profile_id!r}") from exc


def canonical_actions(
    profile: Profile,
    shape: int,
    steps: int | None = None,
    *,
    seed: int | None = None,
) -> np.ndarray:
    """Return the one deterministic prefix-compatible workload action stream."""

    if shape <= 0:
        raise ValueError("shape must be positive")
    count = profile.measurement_steps if steps is None else steps
    if count <= 0:
        raise ValueError("steps must be positive")
    if profile.parity_replay is not None:
        actions = profile.parity_replay["actions"]
        if shape != 1 or count != len(actions) or seed not in (None, profile.run_seed):
            raise ValueError("replay parity requires its exact seeds, lengths, and lane shape")
        return np.asarray(actions, dtype=np.int16).reshape(count, 1)
    if profile.action_stream_version == "captured-policy/v1":
        from turbobench.workloads import policy_decisions

        workload = profile.resolved_workload
        if workload is None or (seed is not None and seed != profile.run_seed):
            raise ValueError("policy stream requires its locked workload and seed")
        decisions = policy_decisions(workload["policy_contract"], workload["policy_actions"])
        if count != len(decisions):
            raise ValueError("policy benchmark must use the entire locked capture")
        return np.repeat(np.asarray(decisions, dtype=np.int16)[:, None], shape, axis=1)
    generator = np.random.default_rng(profile.run_seed if seed is None else seed)
    actions = generator.integers(
        0,
        len(profile.semantic_actions),
        size=(count, shape),
        dtype=np.int16,
    )
    # Exercise every shared action immediately in every lane before the random
    # suffix. This makes short diagnostic runs useful without changing the
    # seeded long-trace contract.
    directed = min(count, len(profile.semantic_actions))
    for step in range(directed):
        actions[step] = (step + np.arange(shape, dtype=np.int16)) % len(profile.semantic_actions)
    return actions


def action_stream_hash(profile: Profile, actions: np.ndarray) -> str:
    payload = {
        "profile": profile.id,
        "semantic_actions": list(profile.semantic_actions),
        "shape": list(actions.shape),
        "dtype": str(actions.dtype),
        "bytes_sha256": hashlib.sha256(actions.tobytes(order="C")).hexdigest(),
    }
    return canonical_json_hash(payload)


def mario_promo_actions() -> tuple[tuple[str, ...], ...]:
    packed = base64.b64decode(_MARIO_PROMO_PACKED)
    if hashlib.sha256(packed).hexdigest() != MARIO_PROMO_PACKED_SHA256:
        raise RuntimeError("embedded Mario promo action payload is corrupt")
    bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8))[: MARIO_PROMO_ACTION_COUNT * 9]
    raw = bits.reshape(MARIO_PROMO_ACTION_COUNT, 9).astype(np.uint8)
    if hashlib.sha256(raw.tobytes()).hexdigest() != MARIO_PROMO_RAW_ACTION_SHA256:
        raise RuntimeError("embedded Mario promo action stream failed provenance hash")
    return tuple(
        tuple(
            button
            for button, pressed in zip(MARIO_BUTTON_ORDER, row, strict=True)
            if button and pressed
        )
        for row in raw
    )


def promo_actions(profile: Profile) -> tuple[tuple[str, ...], ...]:
    if profile.promo_kind == "mario-imported-v1":
        return mario_promo_actions()
    if profile.promo_kind == "breakout-deterministic-v1":
        actions: list[tuple[str, ...]] = []
        for step in range(profile.promo_steps):
            if step in {0, 1, 90, 91, 600, 601, 1200, 1201}:
                actions.append(("BUTTON",))
            elif (step // 75) % 2:
                actions.append(("LEFT",))
            else:
                actions.append(("RIGHT",))
        return tuple(actions)
    actions = []
    for step in range(profile.promo_steps):
        phase = (step // 35) % 3
        labels = ((), ("MOVE_LEFT",), ("MOVE_RIGHT",))[phase]
        actions.append(labels)
    return tuple(actions)


def promo_action_hash(profile: Profile, actions: tuple[tuple[str, ...], ...]) -> str:
    if profile.promo_kind == "mario-imported-v1":
        return MARIO_PROMO_RAW_ACTION_SHA256
    return canonical_json_hash({"profile": profile.id, "actions": actions})


def profile_payload(profile: Profile) -> dict[str, Any]:
    if profile.parity_replay is not None:
        return deepcopy(profile.parity_replay)
    if profile.resolved_workload is not None:
        return deepcopy(profile.resolved_workload)
    return deepcopy(get_profile_document(profile.id).payload)


def profile_hash(profile: Profile) -> str:
    return canonical_json_hash(profile_payload(profile))


def profile_toml(profile: Profile) -> str:
    if profile.parity_replay is not None:
        return f'schema = "turbobench.parity-replay-reference/v1"\nid = "{profile.id}"\nsha256 = "{profile_hash(profile)}"\n'
    if profile.resolved_workload is not None:
        # The resolved JSON is the authority; this TOML is an immutable pointer.
        return f'schema = "turbobench.resolved-workload-reference/v1"\nid = "{profile.id}"\nsha256 = "{profile_hash(profile)}"\n'
    return get_profile_document(profile.id).toml
