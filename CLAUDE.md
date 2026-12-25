# TER Development Guidelines

Last updated: 2026-12-24

## Active Technologies

- Python 3.11+ + sentence-transformers (embeddings), numpy (similarity computation), rich (terminal formatting), sqlite3 (fragment storage)

## Project Structure

```text
src/ter/               # TER 4 hexagon: domain/ ports/ application/ adapters/ bootstrap/
src/ter_calculator/    # TER 3 modules (wrapped by ter adapters during the rebuild)
tests/unit/            # Unit tests
tests/features/        # BDD feature files and step definitions; TER 4 scenarios in ter4/ cite EARS ids with @req:<id> tags
tests/integration/     # Integration tests
tests/golden/          # Golden snapshots freezing TER 3 scores (TER_UPDATE_GOLDEN=1 to regenerate)
tests/contract/        # One suite per port; real adapters and fakes must both pass
tests/schema/          # JSON Schema contracts: writers conform, readers accept what the schema allows
tests/smoke/           # Every CLI subcommand end to end in fresh processes (TER_SMOKE_BIN=<venv>/bin runs an install)
tests/resilience/      # Fuzzers (mutated real documents) and fault injection for every reader and append-only file
tests/mutation/        # Mutation score ratchet (scripts/mutation.py); baseline.json only goes up
tests/sbom/            # The SBOM check (scripts/sbom.py problems); TER_SBOM + TER_SBOM_ENV check CI's against the tested install
tests/architecture/    # Import-contract fitness tests
tests/requirements/    # EARS catalogue lint, trace and ter-req tooling tests
tests/tdd/             # The red/green test-first steps (scripts/tdd.py)
tests/docs/            # Doc checks: relative links, command examples, points index
requirements/          # EARS requirement catalogue (YAML per maturity level) + points.yaml (200 vision points)
tests/equivalence/     # Live (incremental) analysis and explanation == batch on the golden corpus
tests/fixtures/hooks/  # Example Claude Code hook payloads pinned by contract tests
docs/                  # Architecture, user guide, context orchestrator reference
docs/history/          # TER 3 release notes and version plans (history only)
docs/examples/a3/      # Example A3 linked from the README (tests/docs/test_example_a3.py keeps it current)
docs/guides/           # Practical guides: testing, lean, hooks, ears, definition of done, A3, architecture, contributing
sample_sessions/       # Sample JSONL files for testing
```

## Commands

```bash
python dev.py check                       # The CI lint and test jobs (lint, coverage, L0-L4 gates); `python dev.py` lists tasks
python dev.py fast                        # Quick loop: -x, last failures first, no embedding model
python dev.py red TEST                    # Test first: the new test must fail before the change
python dev.py green TEST                  # Then it passes and cites its EARS requirement
python dev.py smoke                       # Every command end to end (CI also runs it against the built wheel)
python dev.py fuzz                        # The resilience fuzzers at 20x their CI examples
python dev.py mutation --changed origin/main  # mutmut over the domain modules a branch changes, held to tests/mutation/baseline.json
python dev.py sbom                        # CycloneDX SBOM of the built wheel to dist/ter.cdx.json (CI uploads it as the sbom artifact)
pytest --test-order-seed=N                # Tests run shuffled; the header names the seed to rerun an order
pytest                                    # Run all tests
pytest tests/unit/test_fragment_store.py  # Run specific module tests
ruff check src/                           # Lint
lint-imports                              # Hexagon dependency rules
pytest tests/golden tests/contract tests/architecture  # L0 gate
ter-req lint --tests tests                # EARS grammar + every req marker cites a known id
pytest --req-trace=req-trace.json && ter-req trace --results req-trace.json --gate L0  # traceability gate
ter-req report --results req-trace.json   # Markdown coverage per level
ter-req points                            # regenerate docs/ter4/points.md (CI runs --check)
pytest tests/equivalence tests/contract                # L1 gate (plus tests/unit/test_ter4_*)
pytest tests/unit/test_ter4_lean_* tests/unit/test_ter4_a3.py tests/golden/test_lean_snapshots.py  # L2 gate
python -m ter observe <session.jsonl> --timeline      # TER 4 L1 report
ter a3 <session.jsonl> --html a3.html --json a3.json   # TER 4 L2 Lean A3 (also python -m ter a3)
python -m ter explain <session.jsonl>                 # L2 findings as text
python -m ter control measure <corpus> --out m.json   # control charts: measure, then
python -m ter control limits m.json --out limits.json  #   natural limits (tunable, --keep)
python -m ter control chart m.json --limits limits.json --html control.html
python -m ter policy check policies.json            # L4 policy file: valid? approved? (exit 1 until approved)
python -m ter policy approve policies.json --by NAME # the human sign-off; any later edit voids it
python -m ter policy shadow policies.json <sessions> --ledger DIR --judge j.csv  # L4 shadow mode: ledger only, nothing delivered
python -m ter hook --event-log DIR --advise policies.json [--ledger DIR] [--limits limits.json]  # L4 live advice on Stop (systemMessage only); --limits lets policies name control signals
python -m ter policy effectiveness --ledger DIR [--json FILE]  # L4: did the advice help? flags policies to recalibrate
ter a3 <session.jsonl> --limits limits.json --html a3.html  # A3 with the session placed against its limits
python -m ter record export <session.jsonl> --out r.json  # content-free ter.record/0.2 (ADR 0007)
python -m ter record verify r.json <session.jsonl>        # rebuild it from the session, list differences
python -m ter record export spans.json                     # any command reads an OpenTelemetry GenAI span export too (ADR 0008)
python -m ter record export s.jsonl --prices sku_price.csv # price from a FOCUS 1.5 SKU Price file (--price-details cost_and_usage.csv for its token labels)
python -m ter record focus r1.json r2.json --billing cost_and_usage.csv --out joined.csv  # join Records to FOCUS billing rows, x_ columns only
python -m ter change post <sessions> --clone DIR --json p.json --judge j.csv  # cost by pull request (ADR 0010); the CSV is private
python -m ter mcp --root ~/.claude/projects            # read-only MCP server over stdio; ended sessions only (quiet 600 s)
python -m ter conformance SessionSource --adapter pkg:Cls --sample s.log  # the contract suite, run on an outside adapter (also PriceBook --arg FILE)
```

## Code Style

Python 3.11+: Follow standard conventions. Dataclasses for models, enums for domain constants, lazy imports in CLI handlers.

## TER 4 rules

- Dependencies point inward: bootstrap → adapters → application → ports → domain. `ter.domain` never imports `ter_calculator`, vendor SDKs or IO modules.
- TER scoring arithmetic lives in `ter.domain.scoring`; `ter_calculator.compute` delegates to it.
- Every versioned document format (`ter.<name>/<version>`) ships a JSON Schema in `src/ter/data/schemas/<name>/<version>.json`; a new field or enum value updates the schema in the same change (`tests/schema`, TER-TST-001..005). Formats without one yet are on `PENDING` in `tests/schema/test_catalogue.py`, which only shrinks.
- Model prices are data in `src/ter/data/price_book.json`, read through the `PriceBook` port (ADR 0003). Never hard-code rates.
- A change to `ter.domain` keeps every module's mutation score at or above `tests/mutation/baseline.json` (TER-TST-015); kill survivors with tests, then `--update` the baseline.
- Scoring changes must show up as a golden snapshot diff, committed on purpose.
- Tag tests with `@pytest.mark.req("TER-XXX-NNN")` for the requirement they verify (a BDD scenario: `@req:TER-XXX-NNN` above it). Every behaviour is an EARS requirement in `requirements/*.yaml` (see `docs/ter4/requirements.md`); new ones start `status: planned` and become `verified` once a passing test cites them.
- Every TER 4 change names the vision point ids it advances (`P044`, …) in its commit message and PR body, and updates those points' `status` and `verification` in `requirements/points.yaml` in the same PR (then `ter-req points`). A point is `done` only when its rules are verified by tests. Index: `docs/ter4/points.md`.
- New `ter` code is strictly typed (mypy overrides in pyproject.toml).
- Analysis is a fold over `ter.event`: `AnalysisEngine.apply` must stay O(1) amortised and idempotent by event id, and batch must equal incremental (`docs/ter4/l1-observed.md`).
- Hook entry points fail open: never raise out of `ter.adapters.driving.claude_hooks`.
- Readers of outside input refuse bad input with their own error (`SessionFormatError`, `PolicyError`, `ControlLimitsError`) or skip and count a bad log line; never an `AttributeError`/`TypeError` from a field of the wrong type. A change to a reader runs `python dev.py fuzz`, and a fuzzer-found input is pinned in `tests/resilience/test_regressions.py`.
- Run TER 4 tools with `PYTHONPATH=src` when the venv's editable install may point at another checkout.
- Lean model (L2): detectors are plugins in `ter.domain.lean.detectors` (register in `DEFAULT_REGISTRY`, add a countermeasure and a follow-up measure, add unit tests with positive, negative and boundary cases). Every finding cites evidence event ids and a published `confidence_rule`; below 0.70 it is uncertain: labelled, counted as waste until verified (ADR 0006), never a trigger for intervention. Thresholds are structural, never token counts; iteration that converges is never rework. See `docs/ter4/l2-explained.md` and ADR 0004.
- Control charts (P201): XmR limits and rules in `ter.domain.lean.control`, limits files through the `ControlLimitsSource` port, page in `reports/control.py`. Only unfavourable signals on ratio or count measures fire; token totals never do. See `docs/ter4/control-charts.md`.
- The TER Record (ADR 0007): `ter.domain.ter_record.build_record` is a pure function of the A3, the events and the judged samples (`src/ter/data/calibration.json`, `CalibrationSource` port). It never carries content: a new field is an identifier, a count or a digest, and its schema stays closed. See `docs/ter4/record.md`.
- The whole spend (ADR 0009, stage C0): a session's `cost` is its own turns; subagent turns are counted and priced in the Record's `subagents` block and never analysed. Cache writes are priced by lifetime, and a rate, a lifetime or a dated model id the data does not name is counted or marked estimated, never inferred.
- See `docs/ter4/architecture.md` and `docs/decisions/`.
- Posting to pull requests (ADR 0010, stage C1): `ter.domain.changes.post_turns` is the named rule `branch-then-next/1`; another rule is another name, never an edit in place. Posted plus unposted equals the sessions' total or the posting is refused. Nothing is built on the rule until a person has judged it (P215). TER makes no network call for pull request state: `ChangeStates` reads local clones or a saved `gh pr list`. Only the `--judge` CSV names pull requests, and it stays on its owner's machine. See `docs/ter4/changes.md`.
- Upstream adapters (ADR 0008): every surface past the Record is an adapter reading or writing files by a pinned version (OpenTelemetry GenAI conventions, FOCUS), never an SDK. A new convention or FOCUS version is added to the adapter's known list with fixtures, never read by guess. The MCP server (`adapters/driving/mcp_server.py`) speaks the protocol by pinned version, offers read-only tools only, and refuses running sessions and paths outside its roots below L5. The conformance kit (`adapters/driving/conformance.py`) holds the generic obligations of the SessionSource and PriceBook contract suites: a new generic obligation goes there, so the suites and the kit stay one list. See `docs/ter4/otel-genai.md`, `docs/ter4/focus.md`, `docs/ter4/mcp.md` and `docs/ter4/conformance.md`.
- Visual reports: renderers in `ter.adapters.driving.reports` (`svg.py`, `html.py`, colours only in `palette.py`) read the `ter.domain.report.SessionReport` view-model; `reports/ter3.py` (`from_ter_result`) is the only piece that reads `TERResult`. `ter_calculator.charts` delegates to these primitives. Rendered output is frozen in `tests/golden/snapshots/report/`. See `docs/ter4/reports.md`.

## Key Modules

### Core Pipeline
`models.py` `loader.py` `intent.py` `classifier.py` `compute.py` `waste.py` `economics.py` `formatter.py` `cli.py` `analyze_pipeline.py`

### Context Orchestrator
`fragment_store.py` `context_graph.py` `budget_optimizer.py` `delta_composer.py` `consistency.py`

### Real-Time & Adaptive
`real_time.py` `adaptive_budget.py` `cost_model.py` `overthinking.py`

### TER 4 Lean (L2, `src/ter/domain/lean/`)
`model.py` `facts.py` `steps.py` `detectors.py` `graph.py` `analysis.py` `countermeasures.py` `a3.py`; renderer `src/ter/adapters/driving/reports/a3.py`; use case `src/ter/application/explain.py`

## CLI Subcommands

`ter analyze` `ter report [--html FILE]` `ter a3` `ter explain` `ter visualize` `ter present` `ter compare` `ter list` `ter watch` `ter budget` `ter context {store|graph|optimize|delta|check}`

TER 4 (`python -m ter`): `observe` `hook` `explain` `a3` `route` `context {bundle|report}` `control {measure|limits|chart}` `policy {check|approve|shadow}` `record {export|verify|focus}` `change post` `mcp` `conformance` `corpus`
