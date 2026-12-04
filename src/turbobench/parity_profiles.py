"""Resolve environment-owned parity suites to exact, portable replay cases."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import BadZipFile, ZipFile

from turbobench.model import Profile
from turbobench.util import read_json, sha256_bytes

SCHEMA = "turbobench.environment-parity/v1"
REPLAY_SCHEMA = "turbobench.parity-replay/v1"
STREAM = "parity-replay/v1"
MAX_STEPS = 1_000_000


def _name(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
        raise ValueError(f"invalid parity profile, case, or state name: {value!r}")
    return value


def _digest(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("parity source requires an exact SHA-256 digest")
    return value


def load_parity_profiles(path: Path, name: str) -> tuple[Profile, ...]:
    try:
        return _load_suite(path, name)
    except (AttributeError, BadZipFile, KeyError, TypeError) as exc:
        raise ValueError(f"invalid environment parity configuration: {exc}") from exc


def _load_suite(path: Path, name: str) -> tuple[Profile, ...]:
    from turbobench.profiles import get_profile, profile_hash

    config = read_json(path)
    if config["schema"] != SCHEMA:
        raise ValueError("unsupported environment parity profile schema")
    base = get_profile(config["base_profile"])
    if not base.native_transition_exact:
        raise ValueError("environment parity requires an exact built-in base profile")
    cases = config["profiles"].get(_name(name))
    if not isinstance(cases, list) or not cases or len(set(cases)) != len(cases):
        raise ValueError(f"parity profile {name!r} must select unique replay cases")

    model_cases = config.get("model_cases", {})
    corpus_path = path.parent / config["action_corpus"] if "action_corpus" in config else None
    corpus = read_json(corpus_path) if corpus_path is not None else None
    recorded_cases = corpus["levels"] if corpus is not None else {}
    if recorded_cases.keys() & model_cases.keys():
        raise ValueError("recorded and model policy case names must be distinct")
    if corpus is not None and (
        corpus["game"] != base.game or corpus["rom_sha256"] != base.asset_sha256
    ):
        raise ValueError("action corpus game or ROM differs from the base profile")

    result = []
    for selected in cases:
        case = _name(selected)
        if case in recorded_cases:
            assert corpus is not None and corpus_path is not None
            replay = _recorded_case(corpus_path.parent, corpus, case, base)
        elif case in model_cases:
            replay = _model_case(path.parent, model_cases[case], base)
        else:
            raise ValueError(f"unknown parity case {case!r}")
        result.append(
            replay_profile(
                {
                    "schema": REPLAY_SCHEMA,
                    "base_profile": base.id,
                    "base_sha256": profile_hash(base),
                    "suite": name,
                    "case": case,
                    **replay,
                }
            )
        )
    return tuple(result)


def _recorded_case(root: Path, corpus: dict[str, Any], state: str, base: Profile) -> dict[str, Any]:
    record = corpus["levels"][state]
    archive = (root / f"{state}.zip").read_bytes()
    digest = _digest(record["program_sha256"])
    if sha256_bytes(archive) != digest:
        raise ValueError(f"action program digest mismatch for {state}")
    if corpus["environment"]["frame_skip"] != base.frame_skip or (
        corpus["environment"]["noop_reset_max"] != 0
        or corpus["environment"]["sticky_action_prob"] != 0
        or corpus["environment"].get("use_fire_reset", False) is not False
    ):
        raise ValueError("recorded action cadence or reset contract differs from parity")
    with ZipFile(BytesIO(archive)) as bundle:
        member = bundle.getinfo("action_program.json")
        if member.file_size > 16 * MAX_STEPS:
            raise ValueError("action program is too large")
        program = json.loads(bundle.read(member))
    if program["policy_type"] != "action-program" or program["schema_version"] != 2:
        raise ValueError("expected a GradLab Go-Explore ActionProgram v2")
    actions: list[int] = []
    for index, count in program["action_runs"]:
        if type(count) is not int or count < 1 or len(actions) + count > MAX_STEPS:
            raise ValueError("invalid action-program run duration")
        actions.extend([index] * count)
    if len(actions) != record["steps"]:
        raise ValueError(f"action program length differs from the corpus for {state}")
    names = program["action_names"]
    return {
        "state": state,
        "state_sha256": _digest(record["state_sha256"]),
        "action_names": names,
        "button_table": [corpus["buttons"][name] for name in names],
        "actions": actions,
        "seed": program["initial_seed"],
        "policy": {"kind": "action-program", "archive_sha256": digest},
    }


def _model_case(root: Path, case: dict[str, Any], base: Profile) -> dict[str, Any]:
    from turbobench.policy_contracts import read_policy
    from turbobench.util import canonical_json_hash

    capture = root / case["capture"]
    saved, environment, metadata = read_policy(capture)
    state = _name(case["state"])
    if saved["checkpoint_sha256"] != _digest(case["checkpoint_sha256"]):
        raise ValueError("model capture differs from the selected checkpoint")
    game = environment.get("game") or environment.get("env_id", "").rsplit(":", 1)[-1]
    if game != base.game or environment["state"] != state:
        raise ValueError("model policy game or start state differs from parity")
    if saved["frame_skip"] != base.frame_skip:
        raise ValueError("model policy cadence differs from parity")
    asset = environment.get("asset") or {}
    if asset.get("sha256") and asset["sha256"] != base.asset_sha256:
        raise ValueError("model policy ROM differs from parity")
    raw = read_json(capture / "actions.json")
    if (
        raw["reset_noop_prefix"] != 0
        or environment["preprocessing"].get("sticky_action_prob", 0) != 0
        or environment["provider_args"].get("use_fire_reset", False) is not False
    ):
        raise ValueError(
            "model parity requires a capture with zero reset NOOPs and no sticky actions"
        )
    table = metadata["action_contract"]["requested"]["table"]
    indices = {tuple(buttons): index for index, buttons in enumerate(table)}
    return {
        "state": state,
        "state_sha256": _digest(case["state_sha256"]),
        "action_names": [f"action_{index}" for index in range(len(table))],
        "button_table": table,
        "actions": [indices[tuple(buttons)] for buttons in raw["actions"][:: base.frame_skip]],
        "seed": saved["selection"]["seed"],
        "policy": {
            "kind": "model",
            "checkpoint_sha256": saved["checkpoint_sha256"],
            "recipe_sha256": saved["recipe_sha256"],
            "capture_sha256": canonical_json_hash(read_json(capture / "capture.json")),
            "actions_sha256": saved["action_sha256"],
        },
    }


def replay_profile(replay: dict[str, Any]) -> Profile:
    from turbobench.profiles import get_profile, profile_hash

    if replay["schema"] != REPLAY_SCHEMA:
        raise ValueError("unsupported resolved parity replay schema")
    base = get_profile(replay["base_profile"])
    if not base.native_transition_exact or profile_hash(base) != replay["base_sha256"]:
        raise ValueError("resolved parity replay has a different base profile")
    case = _name(replay["case"])
    suite = _name(replay["suite"])
    state = _name(replay["state"])
    _digest(replay["state_sha256"])
    names = tuple(map(_name, replay["action_names"]))
    buttons = tuple(tuple(row) for row in replay["button_table"])
    if (
        not names
        or len(names) > 32768
        or len(names) != len(buttons)
        or len(set(names)) != len(names)
        or len({tuple(sorted(row)) for row in buttons}) != len(buttons)
        or any(len(set(row)) != len(row) for row in buttons)
        or any(_name(button) != button.upper() for row in buttons for button in row)
    ):
        raise ValueError("invalid parity replay action table")
    actions = replay["actions"]
    if not 2 <= len(actions) <= MAX_STEPS or any(
        type(index) is not int or not 0 <= index < len(names) for index in actions
    ):
        raise ValueError("invalid parity replay action indices")
    seed = replay["seed"]
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("parity replay requires an explicit 32-bit reset seed")
    policy = replay["policy"]
    fields = {
        "action-program": {"archive_sha256"},
        "model": {"checkpoint_sha256", "recipe_sha256", "capture_sha256", "actions_sha256"},
    }.get(policy["kind"])
    if fields is None or policy.keys() != fields | {"kind"}:
        raise ValueError("invalid parity replay policy identity")
    for field in fields:
        _digest(policy[field])
    return replace(
        base,
        id=f"{base.id}/{suite}/{case}",
        states=(state,),
        semantic_actions=names,
        action_table=dict(zip(names, buttons, strict=True)),
        action_stream_version=STREAM,
        run_seed=seed,
        parity_shapes=(1,),
        quick_parity_shapes=(1,),
        quick_parity_steps=len(actions),
        full_parity_steps=len(actions),
        parity_replay=replay,
    )
