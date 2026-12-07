from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from turbobench.cli import build_parser, main
from turbobench.engine import ComparisonOptions, run_comparison_resolved
from turbobench.parity import (
    ParityOptions,
    _finalize_parity_manifest,
    _requires_ram,
    parity_gate_for_benchmark,
    run_parity_resolved,
    verify_parity_receipt,
)
from turbobench.profiles import get_profile
from turbobench.resolution import fake_resolved, with_runtime
from turbobench.runtime import prepare_runtime


@pytest.fixture
def parity_receipt(tmp_path: Path) -> Path:
    profile = get_profile("supermario/world1-v1")
    authority = prepare_runtime(
        with_runtime(fake_resolved("stable-retro"), version="1.0.1")
    )
    candidate = prepare_runtime(fake_resolved("env-supermariobrosnes-turbo-emu"))
    receipt, result = run_parity_resolved(
        profile,
        authority,
        candidate,
        tmp_path / "parity-receipt",
        ParityOptions(steps=256, shapes=(1,)),
        private_assets={},
        portable_assets={"required": False, "available": True, "assets": []},
    )
    assert result["passed"]
    return receipt


def test_parity_receipt_verifies_exact_checks(parity_receipt: Path) -> None:
    result = verify_parity_receipt(parity_receipt)

    assert result["passed"]
    assert result["artifact_count"] > 0
    assert not list(parity_receipt.rglob("*benchmark-gate*"))


def test_ram_evidence_is_required_only_where_both_adapters_expose_it() -> None:
    stable = fake_resolved("stable-retro")
    stable_turbo = fake_resolved("env-stableretro-turbo")
    breakout = fake_resolved("env-breakoutatari2600-turbo-native")
    vizdoom = fake_resolved("vizdoom")
    vizdoom_turbo = fake_resolved("env-vizdoom-turbo")

    assert _requires_ram(get_profile("supermario/world1-v1"), stable, stable_turbo)
    assert _requires_ram(get_profile("breakout/start-v1"), stable, stable_turbo)
    assert not _requires_ram(get_profile("breakout/start-v1"), stable, breakout)
    assert not _requires_ram(get_profile("vizdoom/basic-v1"), vizdoom, vizdoom_turbo)


def test_benchmark_reuses_matching_shapes_and_executes_missing_shapes(
    parity_receipt: Path,
) -> None:
    profile = get_profile("supermario/world1-v1")
    authority = prepare_runtime(
        with_runtime(fake_resolved("stable-retro"), version="1.0.1")
    )
    candidate = prepare_runtime(fake_resolved("env-supermariobrosnes-turbo-emu"))

    accepted = parity_gate_for_benchmark(
        (parity_receipt,), profile, (candidate, authority), (1,)
    )
    partial = parity_gate_for_benchmark(
        (parity_receipt,), profile, (candidate, authority), (1, 16)
    )

    assert accepted["passed"]
    assert accepted["checks"]["1"]["source"] == "direct receipt"
    assert partial["passed"]
    assert set(partial["checks"]) == {"1"}


def test_two_receipts_support_transitive_turbo_pair_reuse(tmp_path: Path) -> None:
    profile = get_profile("supermario/world1-v1")
    authority = prepare_runtime(
        with_runtime(fake_resolved("stable-retro"), version="1.0.1")
    )
    left = prepare_runtime(fake_resolved("env-supermariobrosnes-turbo-emu"))
    right = prepare_runtime(fake_resolved("env-stableretro-turbo"))
    receipts = []
    for index, candidate in enumerate((left, right)):
        receipt, result = run_parity_resolved(
            profile,
            authority,
            candidate,
            tmp_path / f"receipt-{index}",
            ParityOptions(steps=256, shapes=(1,)),
            private_assets={},
            portable_assets={"required": False, "available": True, "assets": []},
        )
        assert result["passed"]
        receipts.append(receipt)

    gate = parity_gate_for_benchmark(tuple(receipts), profile, (left, right), (1, 16))

    assert gate["passed"]
    assert gate["checks"]["1"]["source"] == "transitive receipts"
    assert len(gate["checks"]["1"]["receipt_ids"]) == 2
    assert "16" not in gate["checks"]


def test_repeatable_parity_receipt_option_is_preserved() -> None:
    args = build_parser().parse_args(
        [
            "compare",
            "supermario/world1-v1",
            "--left",
            "env-supermariobrosnes-turbo-emu",
            "--right",
            "env-stableretro-turbo",
            "--parity-receipt",
            "one",
            "--parity-receipt",
            "two",
        ]
    )
    assert args.parity_receipt == [Path("one"), Path("two")]


def test_comparison_reuses_one_shape_and_executes_a_missing_shape(
    parity_receipt: Path, tmp_path: Path
) -> None:
    profile = get_profile("supermario/world1-v1")
    authority = prepare_runtime(
        with_runtime(fake_resolved("stable-retro"), version="1.0.1")
    )
    candidate = prepare_runtime(fake_resolved("env-supermariobrosnes-turbo-emu"))

    _bundle, result = run_comparison_resolved(
        profile,
        candidate,
        authority,
        tmp_path / "partial-reuse",
        ComparisonOptions(
            quick=True,
            shapes=(1, 16),
            parity_receipts=(parity_receipt,),
        ),
        private_assets={},
        portable_assets={"required": False, "available": True, "assets": []},
    )

    correctness = result["comparison"]["shapes"]
    assert correctness["1"]["correctness"]["source"] == "direct receipt"
    assert correctness["16"]["correctness"]["source"] == "executed pair"



def test_benchmark_reuses_receipt_for_selected_wheels(tmp_path: Path) -> None:
    profile = get_profile("supermario/world1-v1")
    authority = replace(
        prepare_runtime(with_runtime(fake_resolved("stable-retro"), version="1.0.1")),
        selected_artifact={"sha256": "a" * 64},
    )
    candidate = replace(
        prepare_runtime(fake_resolved("env-supermariobrosnes-turbo-emu")),
        selected_artifact={"sha256": "b" * 64},
    )
    assets = {"private_assets": {}, "portable_assets": {"required": False, "available": True}}
    receipt, result = run_parity_resolved(
        profile,
        authority,
        candidate,
        tmp_path / "wheel-parity",
        ParityOptions(steps=256, shapes=(1,)),
        **assets,
    )
    assert result["passed"]

    different_wheel = replace(candidate, selected_artifact={"sha256": "c" * 64})
    gate = parity_gate_for_benchmark((receipt,), profile, (different_wheel, authority), (1,))
    assert not gate["passed"]
    assert any("different candidate artifact" in error for error in gate["errors"])

    _bundle, result = run_comparison_resolved(
        profile,
        candidate,
        authority,
        tmp_path / "wheel-reuse",
        ComparisonOptions(quick=True, parity_receipts=(receipt,)),
        **assets,
    )
    assert result["comparison"]["shapes"]["1"]["correctness"]["source"] == "direct receipt"


def test_receipt_for_a_different_candidate_artifact_fails_closed(
    parity_receipt: Path,
) -> None:
    profile = get_profile("supermario/world1-v1")
    authority = prepare_runtime(
        with_runtime(fake_resolved("stable-retro"), version="1.0.1")
    )
    other_candidate = prepare_runtime(
        with_runtime(
            fake_resolved("env-supermariobrosnes-turbo-emu"), version="9.9.9"
        )
    )

    gate = parity_gate_for_benchmark(
        (parity_receipt,), profile, (other_candidate, authority), (1,)
    )

    assert not gate["passed"]
    assert any("different candidate artifact" in error for error in gate["errors"])


def test_transitive_receipts_require_the_same_exact_authority(tmp_path: Path) -> None:
    profile = get_profile("supermario/world1-v1")
    authorities = (
        prepare_runtime(with_runtime(fake_resolved("stable-retro"), version="1.0.1")),
        prepare_runtime(
            replace(
                with_runtime(fake_resolved("stable-retro"), version="1.0.1"),
                artifact_sha256="different-authority-artifact",
            )
        ),
    )
    candidates = (
        prepare_runtime(fake_resolved("env-supermariobrosnes-turbo-emu")),
        prepare_runtime(fake_resolved("env-stableretro-turbo")),
    )
    receipts = []
    for index, (authority, candidate) in enumerate(zip(authorities, candidates, strict=True)):
        receipt, _result = run_parity_resolved(
            profile,
            authority,
            candidate,
            tmp_path / f"different-authority-{index}",
            ParityOptions(steps=256, shapes=(1,)),
            private_assets={},
            portable_assets={"required": False, "available": True, "assets": []},
        )
        receipts.append(receipt)

    gate = parity_gate_for_benchmark(tuple(receipts), profile, candidates, (1,))

    assert not gate["passed"]
    assert "supplied parity receipts bind different authority artifacts" in gate["errors"]


def test_parity_receipt_tampering_is_detected(
    parity_receipt: Path,
) -> None:
    result_path = parity_receipt / "result.json"
    result_path.write_text(result_path.read_text(encoding="utf-8") + " ", encoding="utf-8")

    verification = verify_parity_receipt(parity_receipt)

    assert not verification["passed"]
    assert any("artifact" in error and "mismatch" in error for error in verification["errors"])


def test_canonical_gate_rejects_short_or_non_pypi_receipt(
    parity_receipt: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(
        [
            "verify-parity",
            str(parity_receipt),
            "--require-canonical",
            "--require-provider",
            "env-supermariobrosnes-turbo-emu",
        ]
    ) == 1
    output = json.loads(capsys.readouterr().out)
    assert "receipt does not contain every canonical parity shape" in output["errors"]
    assert "canonical receipt does not pin the PyPI semantic authority" in output["errors"]
    assert "canonical receipt candidate must be an exact local distribution artifact" in output["errors"]


def test_receipt_with_failed_parity_check_never_verifies(
    parity_receipt: Path,
    tmp_path: Path,
) -> None:
    failed = tmp_path / "failed-receipt"
    shutil.copytree(parity_receipt, failed)
    (failed / "manifest.json").unlink()
    result_path = failed / "result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    result["passed"] = False
    for check in result["checks"].values():
        check["passed"] = False
    result_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _finalize_parity_manifest(failed)

    verification = verify_parity_receipt(failed)

    assert not verification["passed"]
    assert "one or more exact semantic checks failed" in verification["errors"]
