# Cross-provider parity

Each TurboBench workload profile includes performance settings and a parity
contract. The parity contract compares environment behavior against a pinned
original authority. This is a fidelity test, not a speed benchmark, and it does
not apply compatibility shims or tolerance-based comparisons.

The canonical profiles are:

- `supermario/world1-v1`: original `stable-retro==1.0.1`, all four World 1
  start states, shapes 1 and 4, and 4,096 seeded transitions per shape.
- `breakout/start-v1`: original `stable-retro==1.0.1`, the `Start` state,
  shapes 1 and 4, and 4,096 seeded transitions per shape.
- `vizdoom/basic-v1`: original `vizdoom==1.3.0`, shapes 1 and 4, and 4,096
  seeded transitions per shape.

Each transition compares processed observations, lossless native-frame pixel
codes, rewards, termination and truncation flags, selected info values, lane
resets, and snapshot continuation. Mario additionally compares the canonical
2 KiB CPU RAM address space. Stable Retro's RGB888 expansion of NES RGB565 is
decoded to the underlying native pixel code; no lossy frame conversion is
allowed. Breakout decodes Stable Retro's public BGR/RGB565 transport to the
same canonical Stella pixel codes used by the native provider.

Run a quick check against the current working tree while developing. Tracked
changes and nonignored untracked source are copied into an isolated snapshot;
the live checkout is never installed directly.

```bash
uvx --from turbobench-cli turbobench parity supermario/world1-v1 \
  --candidate env-supermariobrosnes-turbo-emu@checkout:/path/to/env-SuperMarioBrosNes-turbo-emu \
  --allow-dirty --quick
```

Use `@VERSION` in the same candidate reference to test an exact PyPI release.
TurboBench resolves and installs that distribution in its own runtime.
Use `@latest` to select the newest eligible release after the quarantine period.

Keep receipts out of source control because they contain machine and
checkout provenance. An ordinary integrity check accepts checkout or diagnostic
workload evidence. For a release, build the exact final wheel first. The
canonical gate requires the full workload, pinned authority, and that wheel:

```bash
turbobench parity breakout/start-v1 \
  --candidate env-breakoutatari2600-turbo-native@artifact:/absolute/path/to/candidate.whl \
  --output /external/evidence/receipt
turbobench verify-parity /external/evidence/receipt
turbobench verify-parity /external/evidence/receipt \
  --require-canonical \
  --require-provider env-breakoutatari2600-turbo-native
```

`--quick`, `--allow-dirty`, `--steps`, `--shapes`, `--seed`, authority
overrides, version selectors, and checkout selectors are diagnostic. Their
receipts cannot satisfy the canonical release gate.

The parity trace uses the same deterministic, prefix-compatible action stream
as comparison correctness and timing. A later `compare` run may repeat
`--parity-receipt PATH` to reuse matching shapes. One receipt can directly
cover an authority/candidate comparison. Two receipts for the selected Turbo
artifacts can establish equality through the same exact authority. Missing
shapes run selected-pair correctness normally; comparison never starts an
unselected authority. Receipt integrity, profile, artifact, authority,
conversion, or action-stream mismatches fail closed.

## Environment-owned replay suites

Select a named suite from a provider's JSON file to check gameplay trajectories
with the same authority and exact comparison rules as a built-in profile.

```bash
turbobench parity minimal \
  --profiles tests/fixtures/level-clear-replays/parity-profiles.json \
  --candidate env-supermariobrosnes-turbo-emu@artifact:/absolute/path/to/candidate.whl \
  --output /external/evidence/mario-level-1
turbobench verify-parity /external/evidence/mario-level-1
```

Mario's `minimal` suite replays the Level 1-1 clear. Its `full` suite contains all
32 level clears as separate one-lane cases. These suites are diagnostic. Release
certification still uses the immutable `supermario/world1-v1` profile.
Supply the ROM and selected saved states through the usual TurboBench asset
discovery or set `TURBOBENCH_ASSET_ROOT`. Mario ships the saved states in its
source checkout, and TurboBench checks each selected state's recorded digest.

The JSON file has schema `turbobench.environment-parity/v1`, a `base_profile`
ID, and a `profiles` object mapping names to ordered lists of case names. Case
names select either source below. Paths are relative to the profiles file.

- Set `action_corpus` to a level-clear manifest. TurboBench reads the adjacent
  GradLab ActionProgram v2 ZIP for each selected level. The manifest supplies
  the button table, state and program hashes, and cadence. The program supplies
  the exact decisions and reset seed.
- Add a `model_cases` entry for each saved policy capture. Its fields are
  `state`, `state_sha256`, `checkpoint_sha256`, and `capture`. The latter
  points to the GradLab capture package consumed by `policy-pack`, with
  `model.zip`, `model.json`, `recipe.json`, `capture.json`, `actions.json`,
  and `provenance.json` in one directory. Capture the model's executed
  controller actions once with zero reset NOOPs and no sticky actions. TurboBench
  verifies the checkpoint, training cadence, and action capture, then replays
  that same sequence against both providers.

The suite lists each case's independently verifiable receipt. Failed cases
retain their evidence in a `.partial` directory and the command exits with
status 1. By default, cases run serially and the suite checks every transition.
If native frames differ, the case reports the total count and saves PNGs for up
to the first three step and lane pairs under `verification/`.

For development, add `--jobs 6 --fail-fast` to the parity command above and
select the `full` suite. `--jobs` sets the maximum number of concurrent
cases. With `--fail-fast`, the candidate in each case compares its initial
state and each subsequent transition against its authority trace. The first
mismatch stops that replay, and the suite cancels other unfinished cases.
`suite.json` lists those cases in `stopped_cases`. A frame mismatch retains
the step, lane, and both frame hashes. To produce PNGs, rerun a named suite
containing the failed case with `--fail-fast` omitted. A suite passes only
if every requested case completes and passes.
