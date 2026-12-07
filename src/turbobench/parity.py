"""ROM-backed, exact cross-provider parity receipts.

Parity is deliberately separate from performance comparison.
Receipts bind the same immutable workload used by comparisons, but running a
comparison never prepares the pinned authority implicitly.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from typing import Any

from turbobench import DISTRIBUTION_NAME, __version__
from turbobench.assets import discover_assets
from turbobench.correctness import compare_reset_distributions, compare_traces
from turbobench.engine import (
    _contract_attestation,
    _execution_spec_for,
    _provider_summary,
    _reset_distribution,
    _trace,
)
from turbobench.lifecycle import EXECUTION_PROTOCOL, AttestationError, require_attestation
from turbobench.model import Profile, ProviderRef, ResolvedProvider, provider_artifact_identity
from turbobench.parity_profiles import load_parity_profiles, replay_profile
from turbobench.profiles import (
    action_stream_hash,
    canonical_actions,
    get_profile,
    profile_hash,
    profile_toml,
)
from turbobench.providers import load_providers
from turbobench.resolution import resolve_pair
from turbobench.runner_client import RunnerCancelled
from turbobench.runtime import HARNESS_REQUIREMENTS, harness_source_hash, prepare_runtime
from turbobench.system import host_record
from turbobench.util import (
    canonical_json_hash,
    find_portability_violations,
    read_json,
    relative_files,
    sha256_file,
    write_json,
)

PARITY_RESULT_SCHEMA = "turbobench.parity-result/v3"
PARITY_MANIFEST_SCHEMA = "turbobench.parity-manifest/v3"


@dataclass(frozen=True)
class ParityOptions:
    allow_dirty: bool = False
    quick: bool = False
    python_minor: str = "3.14"
    steps: int | None = None
    shapes: tuple[int, ...] | None = None
    seed: int | None = None
    command: tuple[str, ...] = ()
    progress: Callable[[str], None] | None = field(default=None, compare=False, repr=False)
    jobs: int = 1
    fail_fast: bool = False

    def report_progress(self, message: str) -> None:
        if self.progress is not None:
            self.progress(message)


def run_parity(
    profile_id: str,
    candidate_ref: ProviderRef,
    output: Path,
    options: ParityOptions,
    *,
    authority_ref: ProviderRef | None = None,
) -> tuple[Path, dict[str, Any]]:
    if options.jobs != 1 or options.fail_fast:
        raise ValueError("parallelism and fail-fast require an environment replay suite")
    profile = get_profile(profile_id)
    resolved_authority, candidate, excluded = _prepare_parity_pair(
        profile, candidate_ref, options, authority_ref=authority_ref
    )
    return run_parity_resolved(
        profile, resolved_authority, candidate, output, options, excluded=excluded
    )


def _prepare_parity_pair(
    profile: Profile,
    candidate_ref: ProviderRef,
    options: ParityOptions,
    *,
    authority_ref: ProviderRef | None,
    cache_context: str | None = None,
) -> tuple[ResolvedProvider, ResolvedProvider, dict[str, tuple[dict[str, str], ...]]]:
    if not profile.accepts(candidate_ref.provider):
        raise ValueError(
            f"{candidate_ref.provider!r} is not a candidate for parity profile {profile.id!r}"
        )
    definitions = load_providers()
    pinned_authority = ProviderRef(
        profile.authority, "version", profile.authority_version
    )
    authority = authority_ref or pinned_authority
    if authority.provider != profile.authority:
        raise ValueError(
            f"authority override must use {profile.authority!r} for {profile.id!r}"
        )
    options.report_progress(f"Resolving exact providers for {profile.id}")
    resolution = resolve_pair(
        profile,
        authority,
        candidate_ref,
        definitions,
        python_minor=options.python_minor,
        allow_dirty=options.allow_dirty,
    )
    options.report_progress(f"Preparing isolated authority runtime for {resolution.left.provider}")
    resolved_authority = prepare_runtime(
        resolution.left,
        checkout_path=Path(authority.value) if authority.selector == "checkout" else None,
        artifact_path=Path(authority.value) if authority.selector == "artifact" else None,
        cache_context=cache_context or profile_hash(profile),
        progress=options.progress,
    )
    options.report_progress(f"Preparing isolated candidate runtime for {resolution.right.provider}")
    candidate = prepare_runtime(
        resolution.right,
        checkout_path=Path(candidate_ref.value) if candidate_ref.selector == "checkout" else None,
        artifact_path=Path(candidate_ref.value) if candidate_ref.selector == "artifact" else None,
        cache_context=cache_context or profile_hash(profile),
        progress=options.progress,
    )
    if authority_ref is not None:
        resolved_authority = _add_diagnostic_reason(
            resolved_authority, "authority override"
        )
    return resolved_authority, candidate, resolution.excluded


def run_parity_suite(
    profiles_path: Path,
    name: str,
    candidate_ref: ProviderRef,
    output: Path,
    options: ParityOptions,
    *,
    authority_ref: ProviderRef | None = None,
) -> tuple[Path, dict[str, Any]]:
    if options.quick or any(value is not None for value in (options.steps, options.shapes, options.seed)):
        raise ValueError("use a named shorter replay suite instead of overriding its exact input stream")
    if options.jobs < 1:
        raise ValueError("parity jobs must be positive")
    profiles = load_parity_profiles(profiles_path, name)
    authority, candidate, excluded = _prepare_parity_pair(
        profiles[0], candidate_ref, options, authority_ref=authority_ref,
        cache_context=canonical_json_hash([profile_hash(profile) for profile in profiles]),
    )
    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)

    cancel = Event()
    requested = {profile.parity_replay["case"]: profile for profile in profiles}

    def run_case(case: str, profile: Profile) -> tuple[str, dict[str, Any]] | None:
        if cancel.is_set():
            return None
        try:
            receipt, result = run_parity_resolved(
                profile, authority, candidate, output / case, options,
                excluded=excluded, cancel=cancel,
            )
        except RunnerCancelled:
            # This invocation owns the new suite directory. Only finalized case
            # receipts belong in its inventory.
            partial = output / f"{case}.partial"
            if partial.is_dir():
                shutil.rmtree(partial)
            return None
        return case, {
            "receipt": receipt.name,
            "receipt_id": read_json(receipt / "manifest.json")["receipt_id"],
            "profile": result["profile"],
            "passed": result["passed"],
            "frame_mismatches": result["frame_mismatches"],
        }

    completed = {}
    with ThreadPoolExecutor(max_workers=min(options.jobs, len(profiles))) as workers:
        futures = [workers.submit(run_case, case, profile) for case, profile in requested.items()]
        try:
            for future in as_completed(futures):
                item = future.result()
                if item is not None:
                    case, result = item
                    completed[case] = result
        except BaseException:
            cancel.set()
            raise

    cases = {case: completed[case] for case in requested if case in completed}
    stopped = [case for case in requested if case not in completed]
    summary = {
        "schema": "turbobench.parity-suite/v1",
        "suite": name,
        "passed": not stopped and all(case["passed"] for case in cases.values()),
        "authority": authority.provider,
        "authority_present": True,
        "requested_cases": list(requested),
        "stopped_cases": stopped,
        "cases": cases,
    }
    summary["suite_sha256"] = canonical_json_hash(summary)
    write_json(output / "suite.json", summary)
    return output, summary


def run_parity_resolved(
    profile: Profile,
    authority: ResolvedProvider,
    candidate: ResolvedProvider,
    output: Path,
    options: ParityOptions,
    *,
    excluded: dict[str, tuple[dict[str, str], ...]] | None = None,
    private_assets: dict[str, Any] | None = None,
    portable_assets: dict[str, Any] | None = None,
    cancel: Event | None = None,
) -> tuple[Path, dict[str, Any]]:
    _require_parity_profile(profile)
    if not profile.compatible(authority.provider, candidate.provider) and not (
        authority.adapter == candidate.adapter == "fake"
    ):
        raise ValueError(
            f"{authority.provider!r} and {candidate.provider!r} are not a compatible pair for {profile.id}"
        )
    final = output.expanduser().resolve()
    partial = final.with_name(final.name + ".partial")
    if final.exists():
        raise FileExistsError(f"parity receipt already exists: {final}")
    if partial.exists():
        raise FileExistsError(f"partial parity receipt already exists: {partial}")
    partial.mkdir(parents=True)
    (partial / "raw").mkdir()
    (partial / "verification").mkdir()
    try:
        discovered_private, discovered_portable = discover_assets(profile)
        assets = private_assets if private_assets is not None else discovered_private
        asset_record = portable_assets if portable_assets is not None else discovered_portable
        if asset_record.get("required") and not asset_record.get("available"):
            raise FileNotFoundError(str(asset_record.get("detail", "canonical assets unavailable")))

        shapes = _parity_shapes(profile, options)
        steps = _parity_steps(profile, options)
        seed = profile.run_seed if options.seed is None else options.seed
        lock = {
            "schema": "turbobench.parity-lock/v2",
            "execution_protocol": EXECUTION_PROTOCOL,
            "python_minor": options.python_minor,
            "harness_dependencies": list(HARNESS_REQUIREMENTS),
            "harness_source_sha256": harness_source_hash(),
            "profile": {
                "id": profile.id,
                "sha256": profile_hash(profile),
            },
            "providers": {
                "authority": authority.portable(),
                "candidate": candidate.portable(),
            },
            "excluded_releases": {
                key: list(value) for key, value in (excluded or {}).items()
            },
            "assets": asset_record,
            "network_disabled_after_resolution": True,
            "host": host_record(),
        }
        (partial / "profile.toml").write_text(
            profile_toml(profile), encoding="utf-8"
        )
        write_json(partial / "resolved-lock.json", lock)
        if profile.parity_replay is not None:
            write_json(partial / "parity-replay.json", profile.parity_replay)

        checks: dict[str, Any] = {}
        visuals: dict[str, Any] = {}
        action_records: dict[str, Any] = {}
        require_ram = _requires_ram(profile, authority, candidate)
        snapshot_prefix, snapshot_suffix = _snapshot_window(profile, steps)
        contract_attestations: dict[str, dict[str, Any]] = {
            "authority": {},
            "candidate": {},
        }
        for side, provider in (("authority", authority), ("candidate", candidate)):
            for shape in shapes:
                contract_attestations[side][str(shape)] = _contract_attestation(
                    partial,
                    provider,
                    profile,
                    shape,
                    assets,
                    asset_record,
                    side=side,
                    cancel=cancel,
                )
            if "reset-distribution" in profile.checks:
                contract_attestations[side]["reset-distribution"] = _contract_attestation(
                    partial,
                    provider,
                    profile,
                    1,
                    assets,
                    asset_record,
                    side=f"reset-distribution-{side}",
                    noop_reset_max=30,
                )
        failed_attestations = [
            f"{side}/{configuration}"
            for side, records in contract_attestations.items()
            for configuration, record in records.items()
            if not record.get("passed")
        ]
        if failed_attestations:
            raise RuntimeError(
                "contract validation failed before parity workloads: "
                + ", ".join(failed_attestations)
            )
        for shape in shapes:
            options.report_progress(
                f"Exact parity trace for {profile.id}, shape {shape}: {steps} transitions"
            )
            actions = canonical_actions(profile, shape, steps, seed=seed)
            stream_hash = action_stream_hash(profile, actions)
            action_records[str(shape)] = {
                "version": profile.action_stream_version,
                "seed": seed,
                "steps": steps,
                "sha256": stream_hash,
            }
            authority_spec = _execution_spec_for(authority, profile, shape, asset_record)
            candidate_spec = _execution_spec_for(candidate, profile, shape, asset_record)
            authority_attestation = contract_attestations["authority"][str(shape)]
            candidate_attestation = contract_attestations["candidate"][str(shape)]
            left_trace = _trace(
                partial,
                authority,
                profile,
                shape,
                actions,
                stream_hash,
                assets,
                side="authority",
                trace_ram=require_ram,
                snapshot_prefix_steps=snapshot_prefix,
                snapshot_suffix_steps=snapshot_suffix,
                cancel=cancel,
                execution_spec_record=authority_spec,
                contract_attestation=authority_attestation,
            )
            right_trace = _trace(
                partial,
                candidate,
                profile,
                shape,
                actions,
                stream_hash,
                assets,
                side="candidate",
                trace_ram=require_ram,
                snapshot_prefix_steps=snapshot_prefix,
                snapshot_suffix_steps=snapshot_suffix,
                reference_trace=(
                    partial / "raw" / f"shape-{shape}" / "trace-authority.json"
                    if options.fail_fast else None
                ),
                cancel=cancel,
                execution_spec_record=candidate_spec,
                contract_attestation=candidate_attestation,
            )
            if cancel is not None and "stopped_at_mismatch" in right_trace:
                cancel.set()
            checks[str(shape)] = compare_traces(
                left_trace, right_trace, profile, require_snapshot=True
            )
            if options.fail_fast and not checks[str(shape)]["passed"] and cancel is not None:
                cancel.set()
            if profile.parity_replay is not None:
                from turbobench.parity_frames import frame_mismatches, write_frame_comparison

                differing = frame_mismatches(left_trace, right_trace)
                frames = []
                if differing and not options.fail_fast:
                    capture_steps = tuple(sorted({item[0] for item in differing[:3]}))
                    prefix = actions[: capture_steps[-1]]
                    prefix_hash = action_stream_hash(profile, prefix)
                    left_frames = _trace(
                        partial, authority, profile, shape, prefix, prefix_hash, assets,
                        side="authority-frames", execution_spec_record=authority_spec,
                        contract_attestation=authority_attestation, capture_steps=capture_steps,
                    )
                    right_frames = _trace(
                        partial, candidate, profile, shape, prefix, prefix_hash, assets,
                        side="candidate-frames", execution_spec_record=candidate_spec,
                        contract_attestation=candidate_attestation, capture_steps=capture_steps,
                    )
                    directory = partial / "verification" / f"shape-{shape}-frames"
                    for mismatch in differing[:3]:
                        frame = write_frame_comparison(directory, mismatch, left_frames, right_frames)
                        frame["file"] = (directory / frame["file"]).relative_to(partial).as_posix()
                        frames.append(frame)
                visuals[str(shape)] = {"count": len(differing), "examples": frames}
                if differing and options.fail_fast:
                    step, lane, expected, actual = differing[0]
                    visuals[str(shape)]["first_difference"] = {
                        "step": step, "lane": lane, "authority_sha256": expected,
                        "candidate_sha256": actual,
                    }
            options.report_progress(
                f"Shape {shape}: {'passed' if checks[str(shape)]['passed'] else 'failed'}"
            )

        distribution_check = None
        if "reset-distribution" in profile.checks:
            seed_count = profile.reset_samples
            options.report_progress(
                f"Seeded reset distribution: {seed_count} one-lane reset samples per provider"
            )
            authority_resets = _reset_distribution(
                partial,
                authority,
                profile,
                assets,
                side="authority",
                seed_count=seed_count,
                execution_spec_record=_execution_spec_for(
                    authority, profile, 1, asset_record, noop_reset_max=30
                ),
                contract_attestation=contract_attestations["authority"][
                    "reset-distribution"
                ],
            )
            candidate_resets = _reset_distribution(
                partial,
                candidate,
                profile,
                assets,
                side="candidate",
                seed_count=seed_count,
                execution_spec_record=_execution_spec_for(
                    candidate, profile, 1, asset_record, noop_reset_max=30
                ),
                contract_attestation=contract_attestations["candidate"][
                    "reset-distribution"
                ],
            )
            distribution_check = compare_reset_distributions(
                authority_resets, candidate_resets
            )

        phase_isolated = all(
            attestation.get("protocol") == EXECUTION_PROTOCOL
            and attestation.get("passed")
            for records in contract_attestations.values()
            for attestation in records.values()
        )
        contracts_promotable = all(
            attestation.get("promotable")
            for records in contract_attestations.values()
            for attestation in records.values()
        )
        passed = phase_isolated and (
            all(check["passed"] for check in checks.values())
            and (distribution_check is None or distribution_check["passed"])
        )
        canonical_workload = (
            profile.parity_replay is None
            and not options.quick
            and options.steps is None
            and options.shapes is None
            and options.seed is None
        )
        official = (
            passed
            and contracts_promotable
            and canonical_workload
            and authority.source_kind == "pypi"
            and authority.source_identity
            == f"pypi:{profile.authority}=={profile.authority_version}"
            and candidate.source_kind == "artifact"
            and not authority.diagnostic_reasons
            and not candidate.diagnostic_reasons
        )
        result = {
            "schema": PARITY_RESULT_SCHEMA,
            "passed": passed,
            "claim": {"status": "official" if official else "diagnostic"},
            "profile": {
                "id": profile.id,
                "sha256": profile_hash(profile),
            },
            "authority": profile.authority,
            "authority_present": profile.authority
            in {authority.provider, candidate.provider},
            "allowed_representation_conversion": profile.allowed_representation_conversion,
            "compatibility_normalization_permitted": False,
            "ram_required": require_ram,
            "snapshot_continuation_required": True,
            "phase_isolated_execution_required": True,
            "contracts_promotable": contracts_promotable,
            "providers": {
                "authority": _provider_summary(authority),
                "candidate": _provider_summary(candidate),
            },
            "checks": checks,
            "reset_distribution": distribution_check,
            "actions": action_records,
            "assets": asset_record,
            "execution_protocol": EXECUTION_PROTOCOL,
            "contract_attestations": contract_attestations,
            "lock_sha256": canonical_json_hash(lock),
            "tool": {
                "distribution": DISTRIBUTION_NAME,
                "version": __version__,
                "source_sha256": harness_source_hash(),
            },
        }
        if profile.parity_replay is not None:
            result["frame_mismatches"] = visuals
        write_json(partial / "verification" / "parity-exact.json", result)
        write_json(partial / "result.json", result)
        _finalize_parity_manifest(partial)
        if not passed and profile.parity_replay is not None:
            return partial, result
        verification = verify_parity_receipt(partial)
        if not verification["passed"]:
            raise RuntimeError(
                "parity receipt failed self-verification: "
                + "; ".join(verification["errors"])
            )
        os.replace(partial, final)
        options.report_progress(f"Parity check complete: {final}")
        return final, result
    except BaseException:
        # Keep failed semantic evidence out of the final receipt path. The
        # partial directory is intentionally retained for diagnosis.
        raise


def verify_parity_receipt(
    receipt: Path,
    *,
    require_canonical: bool = False,
    require_provider: str | None = None,
) -> dict[str, Any]:
    root = receipt.expanduser().resolve()
    if (root / "suite.json").is_file():
        return _verify_parity_suite(root, require_canonical, require_provider)
    errors: list[str] = []
    warnings: list[str] = []
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return {"passed": False, "errors": ["manifest.json is missing"]}
    manifest = read_json(manifest_path)
    if manifest.get("schema") not in {PARITY_MANIFEST_SCHEMA, "turbobench.parity-manifest/v2"}:
        errors.append("unsupported parity manifest schema")
    expected_id = canonical_json_hash({**manifest, "receipt_id": ""})
    if manifest.get("receipt_id") != expected_id:
        errors.append("parity receipt_id does not match its content")
    recorded: set[str] = set()
    for artifact in manifest.get("artifacts", []):
        relative = str(artifact.get("path", ""))
        if not relative or relative.startswith("/") or ".." in Path(relative).parts:
            errors.append(f"unsafe artifact path {relative!r}")
            continue
        recorded.add(relative)
        path = root / relative
        if not path.is_file():
            errors.append(f"artifact is missing: {relative}")
        elif path.stat().st_size != artifact.get("size"):
            errors.append(f"artifact size mismatch: {relative}")
        elif sha256_file(path) != artifact.get("sha256"):
            errors.append(f"artifact hash mismatch: {relative}")
    actual = {path.as_posix() for path in relative_files(root)}
    if actual != recorded:
        errors.extend(f"unrecorded artifact: {path}" for path in sorted(actual - recorded))
        errors.extend(f"recorded artifact absent: {path}" for path in sorted(recorded - actual))
    try:
        result = read_json(root / "result.json")
        lock = read_json(root / "resolved-lock.json")
        replay_path = root / "parity-replay.json"
        profile = (
            replay_profile(read_json(replay_path))
            if replay_path.is_file()
            else get_profile(result["profile"]["id"])
        )
        if profile.id != result["profile"]["id"]:
            errors.append("receipt profile ID differs from the resolved workload")
        if profile.parity_replay is not None and result.get("claim", {}).get("status") != "diagnostic":
            errors.append("environment replay receipt is not diagnostic")
        result_schema = result.get("schema")
        if result_schema not in {PARITY_RESULT_SCHEMA, "turbobench.parity-result/v2"}:
            errors.append("unsupported parity result schema")
        if result_schema == "turbobench.parity-result/v2":
            warnings.append(
                "legacy parity integrity is verifiable, but its execution was not phase-isolated"
            )
        if result["profile"].get("sha256") != profile_hash(profile):
            errors.append("receipt profile hash is inconsistent")
        if (root / "profile.toml").read_text(encoding="utf-8") != profile_toml(profile):
            errors.append("profile.toml does not match the resolved profile")
        if result.get("lock_sha256") != canonical_json_hash(lock):
            errors.append("resolved lock hash is inconsistent")
        if lock.get("profile") != result.get("profile"):
            errors.append("resolved lock profile differs from result.json")
        if result_schema == PARITY_RESULT_SCHEMA:
            _verify_parity_attestations(root, result, lock, errors)
        checks_passed = bool(result.get("checks")) and all(
            check.get("passed") for check in result.get("checks", {}).values()
        )
        action_records = result.get("actions", {})
        if set(result.get("checks", {})) != set(action_records):
            errors.append("action and check shapes differ")
        for shape_text, record in action_records.items():
            try:
                shape = int(shape_text)
                steps = int(record.get("steps", 0))
                seed = int(record.get("seed"))
                expected_hash = action_stream_hash(
                    profile, canonical_actions(profile, shape, steps, seed=seed)
                )
                if record.get("sha256") != expected_hash:
                    errors.append(f"action stream is inconsistent for shape {shape}")
                if record.get("version") != profile.action_stream_version:
                    errors.append(f"action stream version is inconsistent for shape {shape}")
                for side in ("authority", "candidate"):
                    trace = read_json(
                        root / "raw" / f"shape-{shape}" / f"trace-{side}.json"
                    )
                    if trace.get("action_stream_sha256") != expected_hash:
                        errors.append(
                            f"trace action stream is inconsistent for {side} shape {shape}"
                        )
            except (OSError, TypeError, ValueError) as exc:
                errors.append(f"invalid action workload for shape {shape_text}: {exc}")
        if "reset-distribution" in profile.checks:
            checks_passed = checks_passed and bool(
                result.get("reset_distribution", {}).get("passed")
            )
        if bool(result.get("passed")) != checks_passed:
            errors.append("result pass flag is inconsistent with exact checks")
        if not checks_passed:
            errors.append("one or more exact semantic checks failed")
        authority = profile.authority
        authority_version = profile.authority_version
        provider_records = tuple(lock.get("providers", {}).values())
        authority_record = lock.get("providers", {}).get("authority", {})
        candidate_record = lock.get("providers", {}).get("candidate", {})
        if set(lock.get("providers", {})) != {"authority", "candidate"}:
            errors.append("receipt provider roles are incomplete")
        if authority_record.get("provider") != authority:
            errors.append("receipt authority role does not match the parity profile")
        if not profile.accepts(str(candidate_record.get("provider", ""))):
            errors.append("receipt candidate role is not allowed by the parity profile")
        for role, provider in (
            ("authority", authority_record),
            ("candidate", candidate_record),
        ):
            expected_summary = {
                key: provider.get(key)
                for key in (
                    "provider",
                    "version",
                    "adapter",
                    "artifact_sha256",
                    "source_identity",
                    "runtime_id",
                    "compatibility_lineage",
                )
            }
            if result.get("providers", {}).get(role) != expected_summary:
                errors.append(f"receipt {role} summary differs from the resolved lock")
        if require_provider and not any(
            provider.get("provider") == require_provider for provider in provider_records
        ):
            errors.append(f"required provider is absent: {require_provider}")
        authority_records = tuple(
            provider for provider in provider_records if provider.get("provider") == authority
        )
        if not authority or not authority_records or result.get("authority_present") is not True:
            errors.append("the profile's semantic authority is absent")
        if authority_version and not any(
            provider.get("version") == authority_version for provider in authority_records
        ):
            errors.append(f"semantic authority version must be {authority_version}")
        if result.get("compatibility_normalization_permitted") is not False:
            errors.append("semantic receipt permits compatibility normalization")
        if (
            result.get("allowed_representation_conversion")
            != profile.allowed_representation_conversion
        ):
            errors.append("receipt representation conversion differs from the workload")
        if require_canonical:
            if profile.parity_replay is not None:
                errors.append("environment replay receipts are diagnostic")
            if result.get("claim", {}).get("status") != "official":
                errors.append("canonical receipt is not an official parity claim")
            expected_shapes = {str(shape) for shape in profile.parity_shapes}
            if set(result.get("checks", {})) != expected_shapes:
                errors.append("receipt does not contain every canonical parity shape")
            if set(action_records) != expected_shapes or any(
                record.get("steps") != profile.full_parity_steps
                or record.get("seed") != profile.run_seed
                or record.get("version") != profile.action_stream_version
                for record in action_records.values()
            ):
                errors.append("receipt does not use the canonical action workload")
            if any(provider.get("diagnostic_reasons") for provider in provider_records):
                errors.append("canonical receipt contains a diagnostic provider override")
            if any(
                provider.get("provider") != authority
                and provider.get("source_kind") != "artifact"
                for provider in provider_records
            ):
                errors.append("canonical receipt candidate must be an exact local distribution artifact")
            selected = candidate_record.get("selected_artifact") or {}
            if (
                selected.get("sha256") != candidate_record.get("artifact_sha256")
                or selected.get("packagetype") != "bdist_wheel"
            ):
                errors.append("canonical receipt does not bind the exact candidate wheel")
            if not any(
                provider.get("source_kind") == "pypi"
                and provider.get("source_identity")
                == f"pypi:{authority}=={authority_version}"
                for provider in authority_records
            ):
                errors.append("canonical receipt does not pin the PyPI semantic authority")
            assets = lock.get("assets", {})
            if assets.get("required") and not assets.get("available"):
                errors.append("canonical receipt is missing required private assets")
        for payload_path in root.rglob("*.json"):
            if payload_path.name == "manifest.json":
                continue
            errors.extend(
                f"portable output violation: {item}"
                for item in find_portability_violations(read_json(payload_path))
            )
    except (KeyError, OSError, TypeError, ValueError) as exc:
        errors.append(f"parity receipt is inconsistent: {exc}")
    return {
        "passed": not errors,
        "receipt_id": manifest.get("receipt_id"),
        "artifact_count": len(manifest.get("artifacts", [])),
        "errors": errors,
        "warnings": warnings,
    }


def _verify_parity_suite(
    root: Path, require_canonical: bool, require_provider: str | None,
) -> dict[str, Any]:
    errors = ["environment replay suites are diagnostic"] if require_canonical else []
    try:
        suite = read_json(root / "suite.json")
        content = {key: value for key, value in suite.items() if key != "suite_sha256"}
        cases = suite["cases"]
        if suite["schema"] != "turbobench.parity-suite/v1" or not cases:
            raise ValueError("invalid parity suite")
        if suite["suite_sha256"] != canonical_json_hash(content):
            errors.append("parity suite digest is inconsistent")
        declared = {case["receipt"] for case in cases.values()}
        if declared != {path.name for path in root.iterdir() if path.is_dir()}:
            errors.append("parity suite receipt inventory differs")
        stopped = suite.get("stopped_cases", [])
        requested = suite.get("requested_cases", list(cases))
        if (
            not isinstance(stopped, list) or not isinstance(requested, list)
            or len(set(stopped)) != len(stopped)
            or len(set(requested)) != len(requested)
            or set(stopped) & cases.keys()
            or set(requested) != cases.keys() | set(stopped)
            or any(not isinstance(case, str) or Path(case).name != case for case in requested)
        ):
            errors.append("parity suite case coverage is inconsistent")
        if suite["passed"] != (not stopped and all(case["passed"] for case in cases.values())):
            errors.append("parity suite pass flag is inconsistent")
        if stopped:
            errors.append("parity suite stopped before all replay cases completed")
        for name, case in cases.items():
            directory = root / case["receipt"]
            if (
                directory.parent != root
                or directory.name not in (name, f"{name}.partial")
                or directory.is_symlink()
                or not (directory / "manifest.json").is_file()
                or (directory / "suite.json").exists()
            ):
                errors.append(f"invalid receipt directory for parity case {name!r}")
                continue
            result = read_json(directory / "result.json")
            replay = read_json(directory / "parity-replay.json")
            if replay["suite"] != suite["suite"] or replay["case"] != name:
                errors.append(f"parity case {name!r} belongs to a different suite or case")
            if result.get("authority") != suite.get("authority"):
                errors.append(f"parity case {name!r} uses a different authority")
            if any(result.get(key) != case.get(key) for key in ("profile", "passed", "frame_mismatches")):
                errors.append(f"parity case {name!r} summary differs from its receipt")
            check = verify_parity_receipt(directory, require_provider=require_provider)
            if check.get("receipt_id") != case["receipt_id"]:
                errors.append(f"parity case {name!r} binds a different receipt")
            errors.extend(f"{name}: {error}" for error in check["errors"])
    except (KeyError, OSError, TypeError, ValueError) as exc:
        errors.append(f"parity suite is inconsistent: {exc}")
    return {"passed": not errors, "errors": errors}


def _verify_parity_attestations(
    root: Path, result: dict[str, Any], lock: dict[str, Any], errors: list[str]
) -> None:
    attestations = result.get("contract_attestations")
    if (
        result.get("execution_protocol") != EXECUTION_PROTOCOL
        or lock.get("execution_protocol") != EXECUTION_PROTOCOL
        or result.get("phase_isolated_execution_required") is not True
    ):
        errors.append("parity receipt lacks the phase-isolated execution protocol")
    if result.get("claim", {}).get("status") == "official" and not result.get(
        "contracts_promotable"
    ):
        errors.append("official parity receipt has non-promotable contracts")
    if not isinstance(attestations, dict):
        errors.append("parity contract attestations are missing")
        return
    responses: dict[str, dict[str, Any]] = {}
    for path in (root / "verification" / "attestations").glob("*.json"):
        response = read_json(path)
        digest = response.get("contract_attestation", {}).get("attestation_sha256")
        if isinstance(digest, str):
            responses[digest] = response
    expected: dict[tuple[str, str], str] = {}
    for side, records in attestations.items():
        for configuration, attestation in records.items():
            digest = attestation.get("attestation_sha256")
            response = responses.get(digest)
            if response is None:
                errors.append(f"{side}/{configuration} contract attestation is missing")
                continue
            try:
                spec = response.get("execution_spec", {})
                require_attestation(spec, attestation)
            except AttestationError as exc:
                errors.append(f"{side}/{configuration} contract attestation is invalid: {exc}")
                spec = {}
            report = attestation.get("contract_report", {})
            expected_report_hash = canonical_json_hash(
                {key: value for key, value in report.items() if key != "report_sha256"}
            )
            expected_shape = 1 if configuration == "reset-distribution" else int(configuration)
            if (
                report.get("schema") != "turbobench.turbo-contract-report/v1"
                or report.get("report_sha256") != expected_report_hash
                or bool(attestation.get("passed")) != bool(report.get("passed"))
                or spec.get("provider") != lock.get("providers", {}).get(side)
                or spec.get("profile") != lock.get("profile")
                or spec.get("assets") != lock.get("assets")
                or spec.get("constructor", {}).get("shape") != expected_shape
            ):
                errors.append(f"{side}/{configuration} contract binding is inconsistent")
            if not response.get("lifecycle", {}).get("environment_closed"):
                errors.append(f"{side}/{configuration} contract environment was not closed")
            expected[(side, str(configuration))] = str(digest)
    for shape in result.get("checks", {}):
        for side in ("authority", "candidate"):
            path = root / "raw" / f"shape-{shape}" / f"trace-{side}.json"
            lifecycle = read_json(path).get("lifecycle", {}) if path.is_file() else {}
            if (
                lifecycle.get("execution_protocol") != EXECUTION_PROTOCOL
                or lifecycle.get("contract_attestation_sha256") != expected.get((side, shape))
                or lifecycle.get("dynamic_contract_validation_calls") != 0
                or lifecycle.get("environment_closed") is not True
            ):
                errors.append(f"{side} shape {shape} trace attestation is inconsistent")
    if result.get("reset_distribution") is not None:
        for side in ("authority", "candidate"):
            path = root / "raw" / "reset-distribution" / f"{side}.json"
            lifecycle = read_json(path).get("lifecycle", {}) if path.is_file() else {}
            if (
                lifecycle.get("execution_protocol") != EXECUTION_PROTOCOL
                or lifecycle.get("contract_attestation_sha256")
                != expected.get((side, "reset-distribution"))
                or lifecycle.get("dynamic_contract_validation_calls") != 0
                or lifecycle.get("environment_closed") is not True
            ):
                errors.append(f"{side} reset-distribution attestation is inconsistent")


def parity_gate_for_benchmark(
    receipts: tuple[Path, ...],
    benchmark_profile: Profile,
    providers: tuple[ResolvedProvider, ResolvedProvider],
    shapes: tuple[int, ...],
) -> dict[str, Any]:
    """Return valid direct/transitive evidence for each covered benchmark shape."""

    errors: list[str] = []
    entries: list[dict[str, Any]] = []
    selected = {provider_artifact_identity(provider.portable()) for provider in providers}
    selected_by_provider = {identity[0]: identity for identity in selected}
    for receipt in receipts:
        verification = verify_parity_receipt(receipt)
        if not verification["passed"]:
            errors.extend(
                f"{receipt}: {error}" for error in verification.get("errors", [])
            )
            continue
        root = receipt.expanduser().resolve()
        result = read_json(root / "result.json")
        lock = read_json(root / "resolved-lock.json")
        if result.get("execution_protocol") != EXECUTION_PROTOCOL:
            errors.append(
                f"{receipt}: parity evidence predates phase-isolated execution and cannot be reused"
            )
            continue
        if result.get("profile") != {
            "id": benchmark_profile.id,
            "sha256": profile_hash(benchmark_profile),
        }:
            errors.append(f"{receipt}: parity receipt uses a different workload profile")
            continue
        action_records = result.get("actions", {}).values()
        if any(
            record.get("version") != benchmark_profile.action_stream_version
            or record.get("seed") != benchmark_profile.run_seed
            for record in action_records
        ):
            errors.append(f"{receipt}: parity receipt uses an incompatible action stream")
            continue
        authority = provider_artifact_identity(lock["providers"]["authority"])
        candidate = provider_artifact_identity(lock["providers"]["candidate"])
        if candidate not in selected:
            errors.append(f"{receipt}: parity receipt binds a different candidate artifact")
            continue
        if (
            benchmark_profile.authority in selected_by_provider
            and authority != selected_by_provider[benchmark_profile.authority]
        ):
            errors.append(f"{receipt}: parity receipt binds a different authority artifact")
            continue
        entries.append(
            {
                "root": root,
                "receipt_id": verification["receipt_id"],
                "result": result,
                "authority": authority,
                "candidate": candidate,
            }
        )

    authorities = {entry["authority"] for entry in entries}
    if len(authorities) > 1:
        errors.append("supplied parity receipts bind different authority artifacts")

    direct_entries = [
        entry for entry in entries if {entry["authority"], entry["candidate"]} == selected
    ]
    transitive_entries: dict[tuple[str, str, str], dict[str, Any]] = {
        entry["candidate"]: entry for entry in entries
    }
    checks: dict[str, Any] = {}
    for shape in shapes:
        direct = next(
            (entry for entry in direct_entries if _receipt_covers(entry, benchmark_profile, shape)),
            None,
        )
        if direct is not None:
            checks[str(shape)] = {
                "passed": True,
                "source": "direct receipt",
                "receipt_ids": [direct["receipt_id"]],
            }
            continue
        if benchmark_profile.authority not in selected_by_provider:
            left = transitive_entries.get(selected_by_provider[providers[0].provider])
            right = transitive_entries.get(selected_by_provider[providers[1].provider])
            if (
                left is not None
                and right is not None
                and left["authority"] == right["authority"]
                and _receipt_covers(left, benchmark_profile, shape)
                and _receipt_covers(right, benchmark_profile, shape)
            ):
                checks[str(shape)] = {
                    "passed": True,
                    "source": "transitive receipts",
                    "receipt_ids": [left["receipt_id"], right["receipt_id"]],
                }
    return {
        "schema": "turbobench.parity-gate/v1",
        "passed": not errors,
        "errors": errors,
        "receipt_ids": [entry["receipt_id"] for entry in entries],
        "profile": benchmark_profile.id,
        "checks": checks,
        "evidence": [
            {
                "receipt_id": entry["receipt_id"],
                "authority": list(entry["authority"]),
                "candidate": list(entry["candidate"]),
                "actions": entry["result"].get("actions", {}),
            }
            for entry in entries
        ],
    }


def _receipt_covers(entry: dict[str, Any], profile: Profile, shape: int) -> bool:
    record = entry["result"].get("actions", {}).get(str(shape), {})
    check = entry["result"].get("checks", {}).get(str(shape), {})
    try:
        steps = int(record.get("steps", 0))
        seed = int(record.get("seed"))
    except (TypeError, ValueError):
        return False
    if (
        not check.get("passed")
        or steps < profile.measurement_steps
        or seed != profile.run_seed
        or record.get("version") != profile.action_stream_version
    ):
        return False
    recorded = canonical_actions(profile, shape, steps, seed=seed)
    required = canonical_actions(profile, shape, profile.measurement_steps)
    return (
        record.get("sha256") == action_stream_hash(profile, recorded)
        and recorded[: profile.measurement_steps].tobytes() == required.tobytes()
    )


def _finalize_parity_manifest(receipt: Path) -> dict[str, Any]:
    artifacts = [
        {
            "path": relative.as_posix(),
            "size": (receipt / relative).stat().st_size,
            "sha256": sha256_file(receipt / relative),
        }
        for relative in relative_files(receipt)
    ]
    manifest = {
        "schema": PARITY_MANIFEST_SCHEMA,
        "receipt_id": "",
        "tool": {"distribution": DISTRIBUTION_NAME, "version": __version__},
        "artifacts": artifacts,
    }
    manifest["receipt_id"] = canonical_json_hash(manifest)
    write_json(receipt / "manifest.json", manifest)
    return manifest


def _require_parity_profile(profile: Profile) -> None:
    if not profile.native_transition_exact:
        raise ValueError(f"profile {profile.id!r} is not an exact parity profile")


def _parity_shapes(profile: Profile, options: ParityOptions) -> tuple[int, ...]:
    default = profile.quick_parity_shapes if options.quick else profile.parity_shapes
    shapes = default if options.shapes is None else options.shapes
    if not shapes or any(shape <= 0 for shape in shapes):
        raise ValueError("parity shapes must contain positive values")
    return shapes


def _parity_steps(profile: Profile, options: ParityOptions) -> int:
    default = profile.quick_parity_steps if options.quick else profile.full_parity_steps
    steps = default if options.steps is None else options.steps
    if steps <= 0:
        raise ValueError("parity steps must be positive")
    return steps


def _requires_ram(
    profile: Profile, left: ResolvedProvider, right: ResolvedProvider
) -> bool:
    if profile.logical_environment == "supermario":
        return True
    if profile.logical_environment == "breakout":
        return "env-breakoutatari2600-turbo-native" not in {
            left.provider,
            right.provider,
        }
    return False


def _snapshot_window(profile: Profile, steps: int) -> tuple[int, int]:
    prefix = min(profile.snapshot_prefix_steps, max(1, steps // 2))
    suffix = min(profile.snapshot_suffix_steps, steps - prefix)
    if suffix <= 0:
        raise ValueError("parity needs at least two steps for snapshot replay")
    return prefix, suffix


def _add_diagnostic_reason(provider: ResolvedProvider, reason: str) -> ResolvedProvider:
    from dataclasses import replace

    return replace(provider, diagnostic_reasons=(*provider.diagnostic_reasons, reason))
