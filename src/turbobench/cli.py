"""The turbobench v1 command-line interface."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from turbobench import __version__
from turbobench.assets import discover_assets
from turbobench.bundle import verify_bundle
from turbobench.engine import ComparisonOptions, generate_promo_for_bundle, run_comparison
from turbobench.parity import ParityOptions, run_parity, run_parity_suite, verify_parity_receipt
from turbobench.privacy import public_text
from turbobench.profiles import PROFILES, get_profile, profile_hash
from turbobench.providers import load_providers, parse_provider_ref
from turbobench.system import host_record, prerequisites


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="turbobench",
        description="Correctness-gated provider-neutral environment benchmarking",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    doctor = commands.add_parser("doctor", help="check prerequisites, host, and profile assets")
    doctor.add_argument("profile", nargs="?")

    providers = commands.add_parser("providers", help="inspect provider adapters")
    providers_commands = providers.add_subparsers(dest="providers_command", required=True)
    providers_commands.add_parser("list")

    profiles = commands.add_parser("profiles", help="inspect immutable profiles")
    profiles_commands = profiles.add_subparsers(dest="profiles_command", required=True)
    profiles_commands.add_parser("list")

    configure = commands.add_parser("configure", help="save local showcase defaults once")
    configure.add_argument("--benchmark-host", help="default SSH benchmark host")
    configure.add_argument("--policy", type=Path, help="default verified policy package")

    compare = commands.add_parser("compare", help="run a correctness-gated paired comparison")
    compare.add_argument("profile", nargs="?", help="profile ID; inferred from showcase policy")
    compare.add_argument("--left", metavar="PROVIDER_REF", help="defaults to profile authority")
    compare.add_argument(
        "--right",
        metavar="PROVIDER_REF",
        help="defaults to policy training provider/version, or the sole profile candidate",
    )
    compare.add_argument("--promo", action="store_true")
    compare.add_argument(
        "--smoke", action="store_true", help="one pair at n_envs=1,2; no warmups or CI"
    )
    workflow_mode = compare.add_argument_group("policy workflow")
    workflow_mode.add_argument(
        "--showcase", action="store_true", help="two-host policy-backed proof and showcase workflow"
    )
    workflow_mode.add_argument(
        "--policy-benchmark",
        action="store_true",
        help="time the locked policy capture with adaptive scaling; add --showcase for video",
    )
    compare.add_argument(
        "--policy",
        type=Path,
        help="verified policy-pack directory; implies policy benchmark without --showcase",
    )
    compare.add_argument("--benchmark-host", help="SSH host for isolated measurements")
    compare.add_argument("--render-host", default="local", choices=["local"])
    compare.add_argument("--output", type=Path)
    compare.add_argument("--quick", action="store_true", help="diagnostic short workload")
    compare.add_argument("--force-busy", action="store_true", help="diagnostic load override")
    compare.add_argument(
        "--allow-dirty", action="store_true", help="diagnostic dirty-checkout override"
    )
    compare.add_argument("--python", default="3.14", dest="python_minor")
    compare.add_argument("--steps", type=int, help="diagnostic workload step override")
    compare.add_argument("--shapes", type=_shapes, help="diagnostic comma-separated shape override")
    compare.add_argument(
        "--parity-receipt",
        action="append",
        default=[],
        type=Path,
        help="reuse compatible parity evidence; may be supplied more than once",
    )

    parity = commands.add_parser(
        "parity",
        help="run a standardized cross-provider parity check without benchmarking",
    )
    parity.add_argument("profile")
    parity.add_argument("--profiles", type=Path, help="environment-owned parity profiles JSON")
    parity.add_argument("--candidate", required=True, metavar="PROVIDER_REF")
    parity.add_argument(
        "--authority",
        metavar="PROVIDER_REF",
        help="diagnostic override of the profile-pinned authority artifact",
    )
    parity.add_argument("--output", type=Path)
    parity.add_argument("--quick", action="store_true", help="diagnostic short workload")
    parity.add_argument("--allow-dirty", action="store_true")
    parity.add_argument("--python", default="3.14", dest="python_minor")
    parity.add_argument("--steps", type=int, help="diagnostic workload override")
    parity.add_argument("--shapes", type=_shapes, help="diagnostic lane-shape override")
    parity.add_argument("--seed", type=int, help="diagnostic action-seed override")
    parity.add_argument("--jobs", type=int, default=1, help="parallel level checks for a named suite")
    parity.add_argument("--fail-fast", action="store_true", help="stop a named suite at its first mismatch")


    verify = commands.add_parser("verify", help="verify bundle integrity and consistency")
    verify.add_argument("bundle", type=Path)

    publication = commands.add_parser(
        "export-publication", help="verify and export README assets and concise benchmark results"
    )
    publication.add_argument("proof", type=Path)
    publication.add_argument("output", type=Path, nargs="?")
    publication.add_argument("--proof-url", help="public proof archive or release link")
    publication.add_argument(
        "--previous-publication",
        type=Path,
        help="retain earlier proof references without old benchmark prose",
    )

    verify_parity = commands.add_parser("verify-parity", help="verify a portable parity receipt")
    verify_parity.add_argument("receipt", type=Path)
    verify_parity.add_argument(
        "--require-canonical",
        action="store_true",
        help="also require the full clean authority workload for a release gate",
    )
    verify_parity.add_argument(
        "--require-provider",
        help="require this candidate provider to be present in the receipt",
    )

    report = commands.add_parser("report", help="display the bundle's generated report")
    report.add_argument("bundle", type=Path)

    promo = commands.add_parser("promo", help="replay locked providers and generate bound media")
    promo.add_argument("bundle", type=Path)
    promo.add_argument("--diagnostic", action="store_true")
    pack = commands.add_parser(
        "policy-pack", help="lock a GradLab model, training recipe and captured policy actions"
    )
    pack.add_argument(
        "profile", nargs="?", help="comparison definition; inferred from the saved policy game"
    )
    pack.add_argument("--model", type=Path, required=True)
    pack.add_argument("--capture", type=Path, required=True)
    pack.add_argument("--actions", type=Path, required=True)
    pack.add_argument("--mlflow-url", required=True)
    pack.add_argument(
        "--limitations",
        required=True,
        help="episode/excerpt selection and known parity limitations",
    )
    pack.add_argument("--output", type=Path, required=True)
    worker = commands.add_parser(
        "measure-request", help="execute a staged two-host measurement request"
    )
    worker.add_argument("request", type=Path)
    worker.add_argument("--output", type=Path, required=True)
    return parser


def _shapes(value: str) -> tuple[int, ...]:
    try:
        values = tuple(int(item.strip()) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("shapes must be comma-separated integers") from exc
    if not values or any(item <= 0 for item in values) or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("shapes must be unique positive integers")
    return values


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(arguments)
    try:
        if args.command == "doctor":
            return _doctor(args.profile)
        if args.command == "providers":
            _providers_list()
            return 0
        if args.command == "profiles":
            _profiles_list()
            return 0
        if args.command == "configure":
            from turbobench.defaults import configure

            config = configure(args.benchmark_host, args.policy)
            public_config = {**config, "benchmark_host": "<configured private machine>"}
            if "policy" in public_config:
                public_config["policy"] = "<locked private policy path>"
            print(json.dumps(public_config, indent=2))
            return 0
        if args.command == "policy-pack":
            from turbobench.proofs import pack_policy, pack_policy_resolved

            pack = pack_policy if args.profile in PROFILES else pack_policy_resolved

            print(
                pack(
                    args.model,
                    args.capture,
                    args.actions,
                    args.output,
                    args.profile,
                    args.mlflow_url,
                    args.limitations,
                )
            )
            return 0
        if args.command == "measure-request":
            from turbobench.workflow import measurement_worker

            measurement_worker(args.request, args.output)
            return 0
        if args.command == "compare":
            return _compare(args, arguments)
        if args.command == "parity":
            return _parity(args, arguments)
        if args.command == "export-publication":
            from turbobench.publication import export_publication

            output = export_publication(
                args.proof,
                args.output,
                proof_url=args.proof_url,
                previous=args.previous_publication,
            )
            print(json.dumps({"publication": str(output)}, indent=2))
            return 0
        if args.command == "verify":
            result = verify_bundle(args.bundle)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0 if result["passed"] else 1
        if args.command == "verify-parity":
            result = verify_parity_receipt(
                args.receipt,
                require_canonical=args.require_canonical,
                require_provider=args.require_provider,
            )
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0 if result["passed"] else 1
        if args.command == "report":
            integrity = verify_bundle(args.bundle)
            if not integrity["passed"]:
                raise ValueError("bundle verification failed: " + "; ".join(integrity["errors"]))
            print(public_text((args.bundle / "report.md").read_text(encoding="utf-8")), end="")
            return 0
        if args.command == "promo":
            result = generate_promo_for_bundle(
                args.bundle,
                diagnostic=args.diagnostic,
                progress=_print_progress,
            )
            print(
                json.dumps(
                    {"bundle": str(args.bundle.resolve()), "promo": result["promo"]},
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"turbobench: error: {public_text(str(exc))}\n")
    return 2


def _doctor(profile_id: str | None) -> int:
    checked_profiles = [get_profile(profile_id)] if profile_id else list(PROFILES.values())
    payload: dict[str, Any] = {
        "schema": "turbobench.doctor/v1",
        "prerequisites": prerequisites(),
        "host": host_record(),
        "profiles": {},
    }
    for profile in checked_profiles:
        _private, portable = discover_assets(profile)
        payload["profiles"][profile.id] = {
            "profile_sha256": profile_hash(profile),
            "assets": portable,
            "providers": list(profile.providers),
        }
    payload["passed"] = bool(
        payload["prerequisites"]["passed"]
        and payload["host"]["official_v1_platform"]
        and all(
            not item["assets"].get("required") or item["assets"].get("available")
            for item in payload["profiles"].values()
        )
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["passed"] else 1


def _providers_list() -> None:
    providers = load_providers()
    for provider_id in sorted(providers):
        provider = providers[provider_id]
        print(f"{provider.id}\t{provider.adapter}\t{provider.distribution}\t{provider.import_name}")


def _profiles_list() -> None:
    for profile in PROFILES.values():
        print(
            f"{profile.id}\t{profile.game}"
            f"\tshapes={','.join(map(str, profile.measurement_shapes))}"
            f"\tproviders={','.join(profile.providers)}\tparity"
        )


def _compare(args: argparse.Namespace, command: list[str]) -> int:
    from turbobench.defaults import apply_comparison_defaults
    from turbobench.publication import export_publication

    if args.policy is not None and not args.showcase:
        args.policy_benchmark = True
    apply_comparison_defaults(args)
    if args.showcase or args.policy_benchmark:
        from turbobench.workflow import run_workflow

        output = args.output or _default_output(args.profile)
        _print_progress(
            f"{'Policy benchmark' if args.policy_benchmark else 'Showcase'}: {args.profile}; {args.left} vs {args.right}"
        )
        _print_progress(
            f"Locked policy selected; benchmark: remote measurement host; render: local; output: {output}"
        )
        bundle = run_workflow(args, output, _print_progress)
        publication = export_publication(bundle)
        print(
            json.dumps(
                {
                    "bundle": str(bundle.resolve()),
                    "publication": str(publication),
                    "pipeline_passed": True,
                    "mode": "smoke" if args.smoke else "full",
                },
                indent=2,
            )
        )
        return 0
    if args.policy or args.benchmark_host:
        raise ValueError("--policy and --benchmark-host require --showcase")
    definitions = load_providers()
    left = parse_provider_ref(args.left, definitions)
    right = parse_provider_ref(args.right, definitions)
    output = args.output or _default_output(args.profile)
    options = ComparisonOptions(
        promo=args.promo,
        quick=args.quick,
        smoke=args.smoke,
        force_busy=args.force_busy,
        allow_dirty=args.allow_dirty,
        python_minor=args.python_minor,
        steps=args.steps,
        shapes=args.shapes,
        parity_receipts=tuple(args.parity_receipt),
        command=("turbobench", *command),
        progress=_print_progress,
    )
    bundle, result = run_comparison(args.profile, left, right, output, options)
    publication = export_publication(bundle)
    print(
        json.dumps(
            {
                "bundle": str(bundle),
                "publication": str(publication),
                "validity": result["validity"]["passed"],
                "claim": result["claim"]["status"],
                "outcome": result["comparison"]["outcome"],
                "promo": result["promo"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 2 if args.promo and not result["promo"]["generated"] else 0


def _parity(args: argparse.Namespace, command: list[str]) -> int:
    definitions = load_providers()
    candidate = parse_provider_ref(args.candidate, definitions)
    authority = parse_provider_ref(args.authority, definitions) if args.authority else None
    output = args.output or _default_parity_output(args.profile)
    runner, arguments = (
        (run_parity, (args.profile,))
        if args.profiles is None
        else (run_parity_suite, (args.profiles, args.profile))
    )
    receipt, result = runner(
        *arguments,
        candidate,
        output,
        ParityOptions(
            allow_dirty=args.allow_dirty,
            quick=args.quick,
            jobs=args.jobs,
            fail_fast=args.fail_fast,
            python_minor=args.python_minor,
            steps=args.steps,
            shapes=args.shapes,
            seed=args.seed,
            command=("turbobench", *command),
            progress=_print_progress,
        ),
        authority_ref=authority,
    )
    print(
        json.dumps(
            {
                "receipt": str(receipt),
                "passed": result["passed"],
                "authority": result["authority"],
                "authority_present": result["authority_present"],
                **(
                    {"cases": result["cases"], "stopped_cases": result["stopped_cases"]}
                    if "cases" in result else {}
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if result["passed"] else 1


def _default_output(profile_id: str) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    slug = profile_id.replace("/", "-")
    return Path("turbobench-results") / f"{stamp}-{slug}"


def _default_parity_output(profile_id: str) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    slug = profile_id.replace("/", "-")
    return Path("turbobench-parity") / f"{stamp}-{slug}"


def _print_progress(message: str) -> None:
    print(f"turbobench: {public_text(message)}", file=sys.stderr, flush=True)
