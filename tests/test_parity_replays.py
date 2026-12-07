from __future__ import annotations

from base64 import b64encode
from pathlib import Path
from threading import Barrier
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from turbobench import parity
from turbobench.model import ProviderRef
from turbobench.parity_profiles import SCHEMA, load_parity_profiles
from turbobench.profiles import canonical_actions, get_profile
from turbobench.resolution import fake_resolved, with_runtime
from turbobench.runtime import prepare_runtime
from turbobench.util import read_json, sha256_bytes, sha256_file, write_json


@pytest.fixture
def replay_config(tmp_path: Path) -> Path:
    profile = get_profile("supermario/world1-v1")
    levels = {}
    for state in profile.states[:2]:
        archive = tmp_path / f"{state}.zip"
        with ZipFile(archive, "w") as bundle:
            bundle.writestr(
                "action_program.json",
                '{"schema_version":2,"policy_type":"action-program",'
                '"action_names":["noop","right"],"action_runs":[[1,3],[0,2]],"initial_seed":42}',
            )
        levels[state] = {
            "steps": 5,
            "state_sha256": "a" * 64,
            "program_sha256": sha256_file(archive),
        }
    write_json(
        tmp_path / "manifest.json",
        {
            "game": profile.game,
            "rom_sha256": profile.asset_sha256,
            "environment": {"frame_skip": 4, "noop_reset_max": 0, "sticky_action_prob": 0},
            "buttons": {"right": ["RIGHT"], "noop": []},
            "levels": levels,
        },
    )
    config = tmp_path / "profiles.json"
    write_json(
        config,
        {
            "schema": SCHEMA,
            "base_profile": profile.id,
            "action_corpus": "manifest.json",
            "profiles": {"minimal": [profile.states[0]], "full": list(levels)},
        },
    )
    return config


def test_named_sets_select_pinned_cases(replay_config: Path) -> None:
    (minimal,) = load_parity_profiles(replay_config, "minimal")
    full = load_parity_profiles(replay_config, "full")
    assert [profile.states for profile in full] == [("Level1-1",), ("Level1-2",)]
    assert minimal.run_seed == 42
    assert canonical_actions(minimal, 1, 5).ravel().tolist() == [1, 1, 1, 0, 0]
    with pytest.raises(ValueError, match="exact seeds"):
        canonical_actions(minimal, 1, 4)
    with (replay_config.parent / "Level1-1.zip").open("ab") as archive:
        archive.write(b"altered")
    with pytest.raises(ValueError, match="digest mismatch"):
        load_parity_profiles(replay_config, "minimal")


@pytest.mark.parametrize("mismatch", [False, True])
def test_replay_suite_evidence_and_native_frame_examples(
    replay_config: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mismatch: bool,
) -> None:
    authority = prepare_runtime(with_runtime(fake_resolved("stable-retro"), version="1.0.1"))
    candidate = prepare_runtime(fake_resolved("env-supermariobrosnes-turbo-emu"))
    monkeypatch.setattr(
        parity, "_prepare_parity_pair", lambda *args, **kwargs: (authority, candidate, {})
    )
    monkeypatch.setattr(parity, "discover_assets", lambda _: ({}, {"required": False}))
    if mismatch:
        original_trace = parity._trace
        image = np.full((96, 128, 3), 255, dtype=np.uint8)
        changed = image.tobytes()

        def altered_trace(bundle, provider, profile, shape, *args, side, **kwargs):
            trace = original_trace(bundle, provider, profile, shape, *args, side=side, **kwargs)
            if side == "candidate":
                trace["steps"][1]["raw_frame_sha256"][0] = sha256_bytes(changed)
            if side == "candidate-frames":
                trace["frame_captures"]["2"][0] = {
                    "shape": list(image.shape),
                    "rgb": b64encode(changed).decode("ascii"),
                }
            write_json(bundle / "raw" / f"shape-{shape}" / f"trace-{side}.json", trace)
            return trace

        monkeypatch.setattr(parity, "_trace", altered_trace)

    receipt, summary = parity.run_parity_suite(
        replay_config,
        "minimal",
        ProviderRef(candidate.provider, "version", "0.7.4"),
        tmp_path / "receipt",
        parity.ParityOptions(),
    )
    assert summary["passed"] is not mismatch
    case = summary["cases"]["Level1-1"]
    verification = parity.verify_parity_receipt(receipt)
    assert verification["passed"] is not mismatch, verification
    assert not parity.verify_parity_receipt(receipt, require_canonical=True)["passed"]
    assert read_json(receipt / case["receipt"] / "parity-replay.json")["actions"] == [1, 1, 1, 0, 0]
    details = case["frame_mismatches"]["1"]
    assert details["count"] == int(mismatch)
    if mismatch:
        assert case["receipt"].endswith(".partial")
        (example,) = details["examples"]
        assert example["step"] == 2 and example["changed_pixels"] == 96 * 128
        with Image.open(receipt / case["receipt"] / example["file"]) as panel:
            assert panel.format == "PNG"


@pytest.mark.parametrize("mismatch", [False, True])
def test_parallel_fail_fast_stops_candidate_and_other_cases(
    replay_config: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mismatch: bool,
) -> None:
    authority = prepare_runtime(with_runtime(fake_resolved("stable-retro"), version="1.0.1"))
    candidate = prepare_runtime(fake_resolved("env-supermariobrosnes-turbo-emu"))
    monkeypatch.setattr(
        parity, "_prepare_parity_pair", lambda *args, **kwargs: (authority, candidate, {})
    )
    monkeypatch.setattr(parity, "discover_assets", lambda _: ({}, {"required": False}))
    original_trace = parity._trace
    active_cases = Barrier(2)

    def synchronized_trace(bundle, provider, profile, shape, *args, side, **kwargs):
        assert side in {"authority", "candidate"}
        first_level = profile.states == ("Level1-1",)
        if side == "authority":
            active_cases.wait(timeout=15)
            if mismatch and not first_level:
                assert kwargs["cancel"].wait(timeout=15)
        trace = original_trace(bundle, provider, profile, shape, *args, side=side, **kwargs)
        if mismatch and side == "authority" and first_level:
            trace["steps"][1]["raw_frame_sha256"][0] = "f" * 64
            write_json(bundle / "raw" / "shape-1" / "trace-authority.json", trace)
        return trace

    monkeypatch.setattr(parity, "_trace", synchronized_trace)
    receipt, summary = parity.run_parity_suite(
        replay_config,
        "full",
        ProviderRef(candidate.provider, "version", "0.7.4"),
        tmp_path / "receipt",
        parity.ParityOptions(jobs=2, fail_fast=True),
    )
    assert summary["requested_cases"] == ["Level1-1", "Level1-2"]
    assert summary["passed"] is not mismatch
    assert parity.verify_parity_receipt(receipt)["passed"] is not mismatch
    if mismatch:
        assert summary["stopped_cases"] == ["Level1-2"]
        assert list(summary["cases"]) == ["Level1-1"]
        assert not (receipt / "Level1-2.partial").exists()
        case = summary["cases"]["Level1-1"]
        assert case["frame_mismatches"]["1"]["first_difference"]["step"] == 2
        candidate_trace = read_json(
            receipt / case["receipt"] / "raw" / "shape-1" / "trace-candidate.json"
        )
        assert candidate_trace["stopped_at_mismatch"] == 2
        assert len(candidate_trace["steps"]) == 2
    else:
        assert summary["stopped_cases"] == []
        assert list(summary["cases"]) == ["Level1-1", "Level1-2"]
