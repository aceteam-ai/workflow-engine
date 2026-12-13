# Changelog

All notable changes to this project will be documented in this file.

This project uses [PEP 440](https://peps.python.org/pep-0440/) versioning with release candidates (rcN) for pre-release versions.

## [Unreleased]

### Added

- `ParseJSON` and `JSONGet` nodes. `ParseJSON` turns a JSON string into a `JSONValue`, keeping decimal numbers exact instead of rounding them through a float, and rejecting the non-JSON `NaN`/`Infinity` literals; `JSONGet` reads one key from a JSON object. This lets a workflow consume a structured LLM or API reply (`ParseJSON -> JSONGet`) instead of falling back to `Shell`, and closes the vocabulary gap found by the pilot benchmark's structured-extraction task.
- Optional MCP server (`wengine-mcp`) for MCP-speaking harnesses. `pip install "aceteam-workflow-engine[mcp]"` exposes `list_node_types`, `describe_node`, `validate_workflow` and `run_workflow` over stdio, with per-node status and outputs. Uses the nearest `engine.yaml` (or the built-in nodes when none is found) and accepts an explicit `--engine-yaml`/`WENGINE_ENGINE_YAML` (#312).

### Fixed

- `LocalContext` creates the parent directory for namespaced node artifacts, so workflows with `ForEach`, `Filter`, `IfElse` and other embedded sub-workflows no longer fail with `FileNotFoundError` when a nested node id contains a slash.

## [2.0.0rc22] - 2026-11-23

### Fixed

- Single-node workflows preserve inferred input defaults, including data-dependent `default_factory` values, through validation and JSON reload. Loading a serialized workflow with inferred defaults requires its source node in the registry. Older engine versions treat data-dependent factory ports as required (#286).

## [2.0.0rc21] - 2026-11-22

### Fixed

- `JSONValue` keeps `0` and `1` as numbers instead of coercing them to booleans. Nested Decimals serialize as JSON numbers when a float round-trips exactly, with a string fallback for values that would lose precision or overflow. Consumers reading JSON output now get numbers where they previously got numeric strings (#292).

### Internal

- Every test has a 180-second timeout through pytest-timeout using the signal method (#288).

## [2.0.0rc20] - 2026-11-19

### Fixed

- Union and cast-result caches now distinguish constrained member classes, so a weaker schema cannot erase bounds, patterns or enum values from a later union or satisfy a stricter cast target. Equivalent scalar constraints reuse a stable class, and cached constraint metadata is isolated from later edits (#296, #297).
- The bundled `append.json` example uses registered `x-value-type` selectors. All three shipped examples now validate with the current engine (#298, #299).

### Internal

- A reviewed version-bump merge now triggers the tested PyPI publish workflow through the existing trusted publisher. The workflow verifies version sites and artifacts before publishing, then creates the tag and GitHub prerelease. `scripts/bump-version.sh` prepares version changes for a PR; `deploy.sh` remains an emergency-only path (#300, #301).

## [2.0.0rc19] - 2026-09-26

### Fixed

- **`build_single_node_workflow` now keeps field defaults, so optional ports stay optional** (`core/engine.py`, `core/values/schema.py`, #285): the synthesized Input and Output nodes were built from bare value types, discarding each field's `FieldInfo`, and `FieldSchemaMappingValue.to_data_schema` listed every field as required. A node whose input declares a `default` or `default_factory` therefore rejected any single-node run (including `execute_node`) that omitted that port with `Field required`. This was masked before 2.0.0rc17 by the implicit null default on JSON typed properties. Inferred fields now carry their `FieldInfo`: a field with a default records it, as JSON, as an explicit `default` on its field schema, and `to_data_schema` marks only fields without an explicit default as required. Genuinely required ports are still rejected when omitted. A `default_factory` that takes the validated data has no single value to record, so such a field stays required.

  `input_fields` and `output_fields` on `build_single_node_workflow` and `execute_node`, `create_input_node` and `create_output_node` on both `WorkflowEngine` and `NodeRegistry`, and `SchemaParams.from_fields` / `FieldSchemaMappingValue.from_fields` now accept a new exported `FieldDeclaration`: either a bare `ValueType` (required, exactly as before) or a `(ValueType, FieldInfo)` pair, the shape `get_data_fields` returns and `build_data_type` accepts. Existing callers passing bare value types are unaffected. Output ports are all wired to the inner node, so preserving their defaults changes only the advertised schema, not behavior.

  Behavior change: a stored Input or Output field schema that carries an explicit `default` is now non-required, so an invalid default there fails when the node's data type is built, where it was previously logged and ignored.

- **`Node.without_hints()` no longer marks every nested parameter field as explicitly set** (`core/node.py`): stripping hints rebuilt every parameter model with `model_copy(update=...)` over all of its fields, which recorded unset schema fields such as `default: None` as explicitly set. That changed the serialized form of Input and Output nodes and, with the fix above, would have made their fields optional. Only fields that actually changed are now passed to the copy.

## [2.0.0rc18] - 2026-09-18

### Fixed

- **Both schedulers now build their run-local graph by construction rather than by validation** (`execution/replacement.py`, `execution/topological.py`, `execution/parallel.py`, #282): each scheduler's `_execute` upgraded its incoming `ValidatedWorkflow` to a `ReplacementGraph` with `ReplacementGraph.model_validate(...)`, added in #276 and first released in 2.0.0rc17. That call does not reliably produce the class it is called on. Once an embedding application has defined its own node types, `model_validate` on `ReplacementGraph`, and equally on `ValidatedWorkflow` and `ResolvedWorkflow`, returns a plain `Workflow`, silently dropping the validated-only API the schedulers go on to call. The first symptom is an `AttributeError` for `get_initial_ready_nodes` during scheduling setup, which `_execute`'s own handler then converts into a second `AttributeError` for `get_output` on the partial-output path, so the reported crash names a method far from the actual defect. This fires on every execution, not only on error paths. `ReplacementGraph.from_validated()` now constructs the class directly, which always yields the intended type and skips re-validating a graph that is already validated.

  The engine's own test suite cannot observe this: the downgrade does not occur until an embedding application defines node types, so all 1729 tests pass both with and without the fix. It was found by running a downstream application's suite against the engine, which is the only place it reproduces. The underlying reason `model_validate` returns a base class here is still open and is worth a separate investigation; constructing the class directly is correct regardless of that answer.

- **`ExecutionAlgorithm.execute()` now enforces its `ValidatedWorkflow` signature at runtime** (`core/execution.py`, `execution/topological.py`, `execution/parallel.py`, #282): the signature was previously advisory only. A caller that invoked an algorithm's `execute()` directly with a plain `Workflow`, skipping `WorkflowEngine.validate()`, used to fall through into scheduler internals that assume validated-only fields, surfacing as an incidental `AttributeError` with no indication that the workflow itself was the problem. Both schedulers now call a shared `ExecutionAlgorithm.require_validated()` guard as the first thing their public `execute()` does, raising a `WorkflowException.for_engineer` that names the actual type received. This guard is a separate concern from the downgrade above and does not prevent it: the workflow arriving at `execute()` is a genuine `ValidatedWorkflow`, and the downgrade happens later, inside `_execute`.

## [2.0.0rc17] - 2026-09-17

### Added

- Nodes and `on_node_start` may return a replacement `Node` when its input/output contracts are compatible (#174). Both schedulers preserve intermediate casts and caller completion, assign stable flat `replacement_N` IDs, honor child retries and existing Attempt boundaries, and enforce a configurable 256-hop default limit. `ReplacementFrame` and context hooks expose JSON checkpoint/replay state without introducing a durable store; see `docs/node-replacement.md`. Custom algorithms must opt into the new outcome protocol. Cached output overrides are checked against the node's output contract.

- **Resource preflight** (#98): `validate_resources` and `WorkflowEngine.validate_resources` inspect incomplete raw workflow documents using registered resource declarations and a host-supplied `ValidationContext.resource_resolver`. Structured per-node diagnostics distinguish definitive missing/forbidden resources from incomplete coverage; bounded batching, deadlines, deduplication, and cancellation require no node execution, casts, dynamic I/O inference, or default factories.
- **`declared_errors` on `NodeTypeInfo`** (`core/node.py`): an optional list of `DeclaredError` (`name`, default `error_class`, description) documenting the error names a node type may raise into a `Result` err arm. This is the surviving half of the per-node-error-types proposal #234 otherwise rejects: `error_class` stays the closed vocabulary routing and retry key on, and `name` becomes the open per-node vocabulary a node type can document. Documentation-level and non-exhaustive by construction, on purpose: `ResultError`'s schema does not change, a `name` absent from the list is still valid on the wire, and adding a name is not a schema change, so an older stored graph never rejects a newer node's error. A follow-on CI check that cross-references names raised in a node's own tests against its declaration is explicitly out of scope until declarations are actually used by node authors (#237).
- **`name=` on `WorkflowException`, `NodeException`, and `ShouldRetry`** (`core/error.py`): an explicit, opt-in keyword an author sets at a raise site to publish a stable `ResultError.name`. `result_error_from_exception` (`execution/boundary.py`) walks the exception's `__cause__` chain outward-in, starting at the raised exception, and takes the first explicit `name` it finds; a named exception that a generic wrapper (`Node.__call__`'s unhandled-exception path, `NodeExpansionException`) re-raises `from` still reaches the wire under the author's name. If nothing in the chain sets a name, the resolver falls back to today's behavior unchanged: the root cause's type name. `name=""` raises `ValueError` at construction. `WorkflowError` (the ledger shape from `.dump()`) gained the same optional `name` field, populated only from the explicit value, never from the walk, so a host can tell an author-chosen name from a fallback by checking `exception.name is None` (or `WorkflowError.name is None` in the ledger); `ResultError.name` itself carries the same string either way, with no such marker, since its schema does not change (#248).

### Changed

- **`ErrorNode`'s wire `name` is now the author's `error_name`, not a generic wrapper class name** (`nodes/error.py`): `error_name` is a `StringValue` parameter chosen at graph-authoring time, so it is passed through the `name=` channel above rather than folded into `message`. Inside an `attempt`, the materialized `err.name` moves from `"WorkflowException"` to the author's string; `message` is now the author's own `info` text, no longer prefixed with `error_name`. An empty `error_name` still materializes a normal err arm (`name` falls back to `"WorkflowException"`), not an operator error (#248).

- Every `Value` subclass now publishes `x-value-type` through its JSON schema hook, including nested definitions and Float values (#224).

### Fixed

- **`ValidatedWorkflow.validate()` is now idempotent** (`core/workflow.py`, #278): it previously fell through to `Workflow.validate`, redoing `resolve()` (registry lookups plus full input/output type inference on every node) and the required-incoming-edge check even though the workflow was already validated. `WorkflowEngine.execute` calls `self.validate(workflow)` unconditionally, so a caller who validates before executing (a reasonable thing to do, to get a clean diagnostic before starting a run) paid for validation twice, and a host that validates a stored graph at load time as well pays for it a third time. `ValidatedWorkflow.validate()` now returns `self` unconditionally rather than re-running the check. This is safe in practice rather than by construction: validation is relative to a `ValidationContext`'s node and value registries, and a `ValidatedWorkflow` does not remember which context validated it, so this assumes re-validation happens against an equivalent context. That holds for every caller going through `WorkflowEngine`, which builds a fresh `ValidationContext` instance from the engine's own registries on every call, so no such caller ever validates the same workflow against two different registries in the first place. A caller that does need to check a workflow's original graph against a genuinely different registry must keep the pre-validation `Workflow` around and validate that, not a `ValidatedWorkflow` derived from it.
- **A node cancelled during admission now always reaches a terminal hook** (`core/node.py`, #277): `Node.__call__` calls `on_node_start` before entering `context.admit_node(...)`, and admission can raise `asyncio.CancelledError` when a boundary gives up on queued work (or when fail-fast cancels an admitted node while it is still running). `CancelledError` is a `BaseException`, not caught by the surrounding `except Exception`, so the call used to unwind with no terminal hook at all: a host that acquires a resource in `on_node_start` and releases it in a terminal hook leaked that resource on every such cancellation, concentrated exactly in contended fan-out scopes. `Node.__call__` now catches `asyncio.CancelledError` around admission and the run it guards, fires `on_node_error`, and always re-raises: `on_node_error`'s normal "silence the error by returning an output" contract does not apply to a cancellation, since honoring it would stop the cancellation from reaching the boundary that issued it. `on_node_start`'s docstring now states its ordering guarantee explicitly ("about to be considered," not "admitted and will run"), since hosts key resource acquisition off that distinction.
- Registered schema identity now survives extra metadata and constraints (#97). Intrinsic metadata and bounds retain the exact registered class; declared string patterns and enums can no longer bypass validation, and added constraints build a subclass preserving custom casts, serializers, and validation. Conflicting `value_type` / `x-value-type` aliases fail explicitly, and unstamped recursive references fail with the repeated definition name instead of overflowing recursion (#224).

### Breaking changes

- Record schemas now require an explicit `"default"` on every property omitted from `"required"`, including nullable properties (#224). Hand-authored `ValueSchema` JSON that previously relied on an implicit null default now raises `ValueError: Non-required properties need an explicit default`, including schemas passed to `wengine workflow edit add-field`. Add `"default": null` when null is the intended default, supply another valid default, or mark the property required.
- Removed the legacy `title` fallback for registered Value identity (#224). Titles are display metadata, including inside nested `$defs`. Regenerate stored schemas that relied on a title to recover a custom type before upgrading; preserve their recursive references and explicit `x-value-type` markers.
- `WorkflowEngine.execute()` now raises `ValueError` during validation for unwired required input ports, including unreachable nodes and the output node (#95). It no longer schedules an incomplete graph and returns a failed `WorkflowExecutionResult` for a later cast error. Callers that execute stored, possibly incomplete graphs must catch this validation exception or connect every required port before execution.

## [2.0.0rc16] - 2026-09-09

### Added

- **Element-level `Result[T]` eliminators** (`nodes/result.py`): `Unwrap` (`Result[T] -> T`, failing the node on the err arm), a scalar `UnwrapOr` (`Result[T]` plus a wired default of the element type), and `IsOk` (`Result[T] -> bool`, feeding the existing conditional). Every eliminator before this was `Seq`-level, so a lone `attempt` outside a sequence had no legal downstream consumer once `Result` stopped casting to `StringValue` (see the cast fix below). `Unwrap` inside an `attempt` boundary is the value-granularity counterpart to the boundary's own function-granularity early return; outside any boundary it fails the run. A new `PropagatedResultError` carries the original `ResultError` as a side channel, so `result_error_from_exception` returns the root cause unchanged rather than rebuilding it from the unwrap node's own id: `Node.__call__` unconditionally stamps a re-raised exception's `node_id` to the raising node, so without the side channel the boundary would record the bookkeeping hop as the failure site. The ledger still sees the hop through `Unwrap` via its own `on_node_error` (#235).
- **`MatchErrorClass`** (`nodes/conditional.py`): a conditional keyed on `error_class` whose branches must cover every value `ErrorClass` defines, checked at graph validation. A node missing a branch, or carrying a branch key `ErrorClass` does not define, fails validation naming the node and the exact values. Branches are a `StringMapValue` keyed by the `ErrorClass` string rather than named fields, so the required set is read from `ErrorClass` at call time rather than baked in; that is what makes the check react when the vocabulary changes instead of silently passing. Consequence, intended: adding a seventh `ErrorClass` value will fail validation on every stored graph that branches on it until a human updates each one. The alternative is a stored graph routing a new class down a fallback branch indefinitely with nothing surfaced. Exhaustiveness is legitimate here specifically because `ErrorClass` is closed and engine-owned; it would not be for a per-node error type (#236).
- **`attempt` error boundary and scoped cancellation** (`nodes/attempt.py`, `core/boundary.py`, `execution/boundary.py`): `AttemptNode` runs an inner workflow inside an error boundary, producing `Result[B]` instead of letting a member's failure propagate to the run. Boundary containment is orthogonal to `ErrorHandlingMode`: a contained error never reaches run-level `errors`, in `FAIL_FAST` or `CONTINUE` mode. If any member has yielded in the current pass, the boundary holds rather than materializing `err`, new scheduling inside it stops, in-flight members drain to their own normal completion (nothing is force-cancelled), and the boundary re-evaluates from scratch on resume; a member still in `ShouldRetry` backoff when its boundary fails is not re-dispatched. Boundary membership is a plain `/`-prefix test on flat node ids, the same rule `Workflow` already enforces to prevent id collisions, so ids stay flat and downstream ledger, resume, and pin machinery needs no changes to support it. Two new `ExecutionContext` hooks, both with working default implementations, let a host observe a boundary: `on_node_cancelled` (once per pass, for a member that will not run this pass, with a `CancelReason` of `not_scheduled` or `retry_abandoned`) and `on_boundary_error` (when the boundary materializes its `err` arm, mirroring `on_node_finish`). Nesting is supported: a failure fails the innermost enclosing boundary, and an outer boundary's own direct failure blocks and eventually sweeps everything nested under it. The wire shape, flat id table, the reserved `ok` id, and the full boundary semantics are published in `schema/attempt.md` (#201).
- **`Result[T]`**: a registered public value type, ok or err, with the err arm carrying a structured, closed-vocabulary error (`error_class`, `name`, `message`, `node_id`). Tagged rather than a bare union, so `Result[Result[T]]` round-trips with both tags intact and a validated value is always the single `Result` class (#200). The wire shape is published in `schema/result.md`.
- **Hints channel**: every `Node` now carries a `hints` field for host-facing annotations, starting with `max_concurrency` on fan-outs. A host may honor, clamp, or ignore any hint without changing a workflow's result; nothing in the engine reads `Node.hints`, and `Node.without_hints()` / `Workflow.without_hints()` erase them for that exact contract test. A node pin (routing a fan-out to a specific machine) is deliberately not part of this channel, since it is host-specific rather than host-independent; see `schema/hints.md` (#203).
- **Eliminators for `Seq[Result[T]]`** (`nodes/result.py`): `Partition`, `UnwrapOr`, `AllOk`, `FirstError`, a small closed vocabulary for consuming a sequence of `Result[T]` values decided once so no combinator has to grow its own error handling (#202). `Partition` splits into oks and errs while keeping the 0-based index each element held in the original sequence, via parallel `ok_indices`/`err_indices` outputs, so a host can recover which original position failed instead of only a compacted, position-blind list. `UnwrapOr` takes its default/marker as a required wired input of the element type rather than a synthesized one, so no plausible-looking value is ever invented for a `T` with no sensible default; this also serves as the migration shim for hosts relying on the old absorb-and-substitute behavior. `AllOk` is the all-or-nothing collapse to `Result[Seq[T]]`, and `FirstError` reports the first err, if any; both scan in order and agree on which error is "first".

### Fixed

- **`Result[T]` is now assignable only to `Result`** (#232): `Result` had no caster entries for `StringValue` or `JSONValue`, so caster resolution fell through to the blanket "cast anything" casters on `Value`. A `Result`-typed edge into either target passed graph validation, and both arms then decayed into a Pydantic repr: an ok arm lost its payload, and an err arm arrived downstream as a string epitaph inside a `Seq[StringValue]` indistinguishable from real data. That is the exact failure `Result[T]` exists to prevent, reachable through the cast table on a graph that validated. `Result` now registers its own casters to both targets that always decline, shadowing the blanket casters, so `Edge.validate_types` refuses the edge at graph validation and `Workflow.get_output` refuses it at the output boundary. `cast_result_to_result` (ok-arm widening) is unchanged, and JSON serialization at an outermost HTTP boundary goes through `model_dump` rather than the cast table, so it is unaffected.
- **`SequenceValue[Value]` (the fully-open sequence) now round-trips, matching `StringMapValue[Value]`** (#222): `SequenceValueSchema.items` accepts a bare `true`, the same "any" spelling `StringMapValueSchema.additionalProperties` already used, and `SequenceValue.to_value_schema()` emits `items: true` when the item type is `Value` rather than delegating to `Value.to_value_schema()`. Before this, `SequenceValue[Value].to_value_schema()` succeeded and produced a valid `SequenceValueSchema`, but calling `.to_value_cls()` on that schema raised `NotImplementedError`, since nothing mapped an item schema back to the bare `Value` type. An inbound bare `{"type": "array"}` also now builds `SequenceValue[Value]`, matching how a bare `{"type": "object"}` already built `StringMapValue[Value]`. Parameterized sequences (`SequenceValue[IntegerValue]`, `SequenceValue[Result[T]]`, and constrained variants) are unaffected.
- **Class docstrings no longer leak into published schemas as `description`** (#222): Pydantic seeds a model's JSON Schema `description` from the class's own docstring by default, which was surfacing implementation docstrings (e.g. `DateValue`'s) in `to_value_schema()` output. This was most visible on the item schema `SequenceValue[Value]` used to emit for `Value` itself, the entire `Value` class docstring, before the round-trip fix above removed that particular emission. The underlying leak was general, not specific to that one path, so the fix is in the shared schema-generation helper used by `Value.to_value_schema()` and `get_data_schema()`, covering every class reachable through a generated schema, not just the one case that surfaced it.
- `BaseValueSchema.build_value_cls()` now raises an error naming the offending schema instead of a bare `NotImplementedError("Subclasses must implement this method")`. This base implementation is only reached for a schema that matched none of the more specific `ValueSchema` shapes (a bare `items: {}`, `additionalProperties: {}`, `{}`, or a leaked `oneOf`), and the previous message gave no clue which call or which schema produced it.
- **`SequenceValue[T]` / `StringMapValue[V]` now delegate to their item type's own `to_value_schema()`** (#215): previously these generic containers fell back to the generic default (Pydantic's `model_json_schema()` plus a bare `x-value-type` tag), which does not route a nested type through its own overridden `to_value_schema()`. For an item type like `Result[T]`, which publishes a different wire shape (`ok`/`err` siblings) than its raw Pydantic schema (an untagged discriminated union), the embedded schema was unreconstructable and `validate_value_schema()` raised `NotImplementedError`. `SequenceValue[Result[T]]`, the shape `for_each(attempt(w))` produces, could compute internally but could not be declared as a workflow's own `InputNode`/`OutputNode` field. Both container types now embed the item type's own schema directly, at any nesting depth, the same way `Result[T]` already delegated to its own item type. `UnionValue` already had this delegation. `DataValue[D]` has the same symptom (a `Data` class with a `Result[T]` field fails to round-trip too) but via a distinct mechanism, `Data`-class schema generation off of raw `model_json_schema()` rather than per-field delegation, used for every node's `parameter_schema`; fixing it would change the wire shape of every node's parameters, so it is left for a follow-up (#220) rather than folded into this fix.
- **`Result[T]`'s raw Pydantic schema now matches its published wire shape** (#220): `Result[T].model_json_schema()` used to publish a discriminated union of the internal `_OkRoot`/`_ErrRoot` models, a different shape than `Result[T].to_value_schema()`'s `ok`/`err` object (`schema/result.md`). A `__get_pydantic_json_schema__` hook on `Result` makes `model_json_schema()` return `to_value_schema()`'s own output, key for key, rather than a second, independently-generated shape. `to_value_schema()` itself changed too: the `err` arm (always `ResultError`) is now fully inlined, with every internal `$ref`/`$defs` resolved away, since Pydantic's own `$ref` bookkeeping cannot tolerate a self-contained reference block it did not generate itself, and a `$ref`-based rendering from one path plus an inlined one from the other is exactly the two-spellings problem this hook exists to close. `schema/result.md`'s published example is updated to match. This closes the raw-schema gap #215 left open: `SequenceValue[Result[T]].model_json_schema()` fed through `validate_value_schema()` and `to_value_cls()` raised `NotImplementedError`, and so did the dynamically built input types of `Partition`, `UnwrapOr`, `AllOk`, and `FirstError` (#202), all of which have `Result`-typed inputs. Every node's `parameter_schema` dumps byte-identical to before this change; none of the 42 registered node classes changed.
- **Hints no longer serialize when empty** (#217): a `Node` with no hints set now dumps with no `hints` key at all, instead of `{"hints": {"max_concurrency": null}}`. The hints channel (#203) was opt-in, but its addition had changed the serialized form of every existing node regardless of whether it used the feature. `max_concurrency` is omitted from a `Hints` dump when unset, and `hints` is omitted from a `Node` dump when it carries nothing, so a hint-free graph now round-trips byte-identical to its pre-hints form. A node that does carry a hint, or a `Hints` key this engine doesn't recognize (`extra="allow"`), still serializes unchanged.
- Removed the stale `License :: OSI Approved :: MIT License` classifier from `pyproject.toml`, which contradicted the `license = "LicenseRef-Elastic-2.0"` field set during the relicense in #184. There is no OSI classifier for Elastic License 2.0, so the `license` field alone now stands (#207).

### Changed

- **`error_class` is now populated at the raise sites in `nodes/`** (#238), going from one explicitly classified site to six of seven. `ShouldRetry` now defaults to `ErrorClass.SYSTEMIC` rather than `None`, so a host reading the raw exception through `on_node_retry` sees a populated field before any boundary coalesces it. Every classifiable site here is `validation`, because a pure computation library only fails on its input: divide by zero, an empty `Minimum`/`Maximum` sequence, a non-positive `Factorization` input (previously a bare `ValueError`), and a reserved-id collision in `attempt`. `ErrorNode` is left implicit on purpose, since its `error_name` is an arbitrary author-supplied string with no inferable cause. Note for hosts: this engine ships no node that performs network I/O, so `timeout`, `unreachable`, `rate_limit` and `permission` have no raise sites here and cannot be populated from the engine. Classifying those belongs in the host's own nodes, where the I/O is; tests pin all three retry-relevant classes at the boundary so the materialization path is covered regardless.
- **`ErrorClass` moved to `core/error.py`**, re-exported from `core/values/result.py` with the wire shape unchanged, so `WorkflowException` (and `NodeException`, `ShouldRetry`) can carry an optional `error_class` without `core/error.py` importing `core/values`. `WorkflowError` gained the same optional `error_class` field. The two engine-internal input-validation failure sites now set `error_class="validation"`; every other exception defaults to `"systemic"` unless a host or node sets its own (#201).
- **Wire format**: `SequenceValue[T].to_value_schema()` and `StringMapValue[V].to_value_schema()` now embed the item type's schema inline (`items` / `additionalProperties`) instead of a `$ref` into a `$defs` entry generated by Pydantic. Schemas produced before this change (with `$ref`/`$defs`) still validate and resolve correctly; only newly-generated schemas take the inlined form. Constraints such as `minItems`/`maxItems`/`minProperties`/`maxProperties` are unaffected.
- Relicensed from Apache-2.0 to the Elastic License 2.0 (#184).

## [2.0.0rc15] - 2026-07-06

### Fixed

- `NodeRegistry.extend()` now handles reregistration correctly (#180).
- `StakeholderLevel.__le__` / `__ge__` now match the semantic ordering (#176, #179).

### Internal

- `release.sh` now aborts if `CHANGELOG.md` has no section for the version being released, so releases can't be tagged without documented changes (#173).

## [2.0.0rc14] - 2026-07-02

### Added

- **`DateValue`** — first-class ISO 8601 datetime type for human-facing instants, with casts from Unix seconds and ISO string parsing (#169, #170).
- **`Now` node** — outputs the current UTC instant as `DateValue`.
- **`WorkflowEngine.execute_node` API** — run a single node as a tool call, with input/output fields inferred from the node's resolved types (including dynamic shapes driven by `params`); `wengine node run` now routes through the full execution pipeline (#171).

### Changed

- Improved `UnionValue` ergonomics for `Data` construction and pyright (#172).
- Relicensed from MIT to Apache-2.0, with a `NOTICE` file for attribution.

### Fixed

- Register comparison and logic nodes (`Equal`, `NotEqual`, `GreaterThan`, `GreaterThanEqual`, `LessThan`, `LessThanEqual`, `And`, `Or`, `Not`) in the builtin entry-point table so `wengine init` and distribution discovery include them.

## [2.0.0rc13] - 2026-06-29

### Added

- **Arithmetic nodes** — built-in numeric nodes built on `UnionValue` ports (#167).
- **`UnionValue`** for type-union ports, allowing a single port to accept any of several value types (#154, #166).
- **Comparison and logic nodes** — built-in boolean nodes for branching and gating workflows:
  - Comparison: `Equal`, `NotEqual`, `GreaterThan`, `GreaterThanEqual`, `LessThan`, `LessThanEqual` (two `FloatValue` inputs → `BooleanValue`).
  - Logic: `And` and `Or` are variadic (a `num_arguments` parameter controls how many boolean inputs appear, like `Add`), plus a unary `Not`.
  - `Equal` / `NotEqual` compare with `math.isclose`. They are exact by default (`rel_tol` and `abs_tol` both default to `0`) and accept optional `rel_tol` / `abs_tol` parameters to absorb floating-point rounding when needed.
- Async `get_env` on `ValidationContext` and `ExecutionContext` (#159).

### Changed

- `FloatValue` is now backed by `Decimal` for exact decimal arithmetic (#161).
- Faster execution scheduling via incremental ready-node tracking (#165), plus node, workflow, value, and iteration performance improvements adopted from autoresearch (#163, #164).
- Standardized capitalization of "AceTeam" across the codebase.

### Fixed

- Pyright typing fixes across core and tests, including `FloatValue` / `JSONValue` constructors.

### Internal

- Bumped Pyright.
- Dependency bumps: `cryptography` 46.0.7 → 48.0.1 (#162).
- Refreshed node-authoring API docs and fixed stale references (#150).

## [2.0.0rc12] - 2026-05-29

### Added

- **Distributed node sources** — install node implementations from published packages, git repositories, forge shorthands, and local directories, and reference them from workflows through an operator-controlled `engine.yaml` name map built on Python entry points (#136, #137, #138, #139, #142, #143, #144, #145, #146):
  - `wengine init` scaffolds an `engine.yaml` (and, in standalone mode, a backing `uv` project) seeded with the builtin nodes (#142).
  - `wengine install <target>` adds a node-source distribution with `uv` and maps its nodes. Targets accept PEP 508 PyPI requirements, `git+` URLs, `github:` / `gitlab:` (and bare `owner/repo`) shorthands resolved over HTTPS to pinned tarballs, and local `./path` editable installs. `--only`, `--as`, and `--prefix` control how nodes are mounted; a bare `wengine install` syncs the environment to `uv.lock` (#138, #139, #143).
  - `wengine uninstall <name>` / `--dist <name>` removes a name mapping (or a whole distribution), reconciling the distribution's `pyproject.toml` extras and `uv` to match what remains mapped (#145).
  - `wengine verify` validates a workflow against the resolved engine, with walk-up discovery of the nearest `engine.yaml` (#144).
  - `engine.yaml` schema with entry-point-based node refs: glob mounts (`"*"`, `"<prefix>:*"`) and explicit `<distribution>:<entryPoint>` entries that override globs (#137).
- POSIX `wengine.sh` shim that bootstraps a private `uv` venv and runs the version-pinned CLI, packaged with the `wengine` Claude Code plugin (#133).
- Compact value-type schemas, richer `node list` output, and an Input/Output guard in the CLI (#130).

### Changed

- The `wengine` skill is now distributed as a Claude Code plugin through the shared `aceteam-ai/marketplace` rather than a self-published marketplace (#131, #135).
- Standardized on `ruamel.yaml` for all YAML handling and dropped `pyyaml` as a direct dependency; `engine.yaml` reads and writes now preserve comments and key order (#143, #148).

### Fixed

- Prevent the user's own `wengine` config from leaking into the test environment (#134).

### Internal

- Renamed `write_nodes_block` → `replace_nodes_block` to make its full-block-replacement contract explicit (#149).
- Design doc for distributed node sources, later graduated into a reference doc (#136, #146).
- Dependency bumps: `urllib3` 2.6.3 → 2.7.0 (#141), `idna` 3.11 → 3.15 (#140).

## [2.0.0rc11] - 2026-05-06

### Added

- New `wengine` CLI (#127, #128, #129) shipped as the `wengine` console script. Provides:
  - `config path` / `config show` for inspecting the active config (`platformdirs`-located YAML by default).
  - `schema list` / `check` / `parse` for working with the value-type system, including the `x-value-type` form for concrete types and standard JSON Schema composition for generics.
  - `node list` / `info` / `check` / `run` for inspecting and executing single nodes.
  - `workflow init` / `check` / `describe` / `run` for scaffolding, validating, summarising, and executing workflows.
  - `workflow edit add-node` / `update-node` / `remove-node` / `add-field` / `update-field` / `remove-field` / `add-edge` / `remove-edge` / `possible-edges` for building workflows incrementally with full type-checked validation on every edit. Schema-changing edits auto-prune now-incompatible edges with a stderr warning.
- Claude Code skill at `.claude/skills/wengine/SKILL.md` (plus a starter `config.example.yaml`) that turns the CLI into a playbook agents can follow end-to-end.
- TOML serialization/deserialization support on all immutable models (#117), alongside the existing JSON and YAML round-trips (#116).
- "Type casting between `Value` types" guidance in `docs/cli.md` explaining the implicit-cast behavior at edge boundaries (#129).

### Changed

- Node registry name is now decoupled from the node class: aliases in the registry (or `engine.yaml`) can differ from the Python class name, enabling per-deployment renames and overrides without touching node code (#122).
- Node auto-registration now skips parameterized generic aliases (e.g. `Node[Data, Data, P]`) that Pydantic synthesizes as intermediate classes when a concrete subclass writes `class FooNode(Node[I, O, P])`. Only concrete subclasses register on `NodeRegistry.DEFAULT` (#125).

### Fixed

- `WorkflowException` is now correctly serialised in `LocalContext.on_node_error` (#121).
- `Edge.source_key_path_string` no longer iterates a single-segment string character-by-character (`"nums"` rendered as `"n.u.m.s"`); joins the normalised path tuple instead (#126).

### Internal

- Shared test fixtures and node types lifted into `tests/conftest.py` so per-file test files no longer re-declare them (#124).
- Dependency bumps: `pytest` 9.0.2 → 9.0.3 (#120), `python-dotenv` 1.2.1 → 1.2.2 (#119), `cryptography` 46.0.6 → 46.0.7 (#118).

## [2.0.0rc10] - 2026-04-13

### Added

- Convenience instantiators for `WorkflowException` and `ValidatedWorkflow` added to the top-level exports (#112).

### Changed

- `Context.on_node_error` is now restricted to `WorkflowException`, matching the exception type it is always invoked with (#112).

## [2.0.0rc9] - 2026-04-06

### Fixed

- Restored a missing `StakeholderLevel` import that broke the stakeholder-level exception system introduced in rc8 (#111).

### Internal

- Enabled the RUF lint rule set (#111).

## [2.0.0rc8] - 2026-04-01

### Changed

- **Breaking:** Replaced the `UserException` system with stakeholder-level exceptions, so error visibility is expressed through `StakeholderLevel` rather than a single user-facing exception type (#110).
- **Breaking:** Nodes now support static input and output types via `static_input_type` / `static_output_type`, alongside the existing dynamic (`params`-driven) type resolution (#109).
- `on_node_start` may now return a `Workflow` to short-circuit and replace an expanded node (#106).
- `ForEach` no longer expands for empty sequences (#100).
- Streamlined asyncio-related performance (#105).
- Enforced display-name readability for nodes and fields (#101).

### Internal

- Added a pre-commit hook for automatic formatting, with ruff handling import ordering.
- Dependency bumps: `cryptography` 46.0.5 → 46.0.6 (#104), `pygments` 2.19.2 → 2.20.0 (#103), `requests` 2.32.5 → 2.33.0 (#102).

## [2.0.0rc7] - 2026-03-24

### Changed

- **BREAKING**: Type resolution is now async and contextual; `can_cast_to()` and `cast_to()` receive a `ValidationContext` enabling context-dependent type compatibility (#94)
- All node hooks (`on_node_expand`, `on_node_finish`, `on_node_error`) now consistently receive the post-cast input (#94)

## [2.0.0rc6] - 2026-03-24

### Added

- Deep output field selection on edges: output fields can now be selected using dot-separated paths to extract nested values (#90)

## [2.0.0rc5] - 2026-03-01

### Added

- `remove_node_class` and `remove_value_class` methods on registry builders; in lazy builders, removals are applied after all additions at build time so a removal always wins regardless of call order (#82)

### Changed

- **BREAKING**: Workflow execution methods now return `WorkflowExecutionResult` instead of `tuple[WorkflowErrors, DataMapping]`. The result object unifies output, errors, and node yields into a single value with a `status` field (`SUCCESS`, `ERROR`, or `YIELDED`) (#84)
- **BREAKING**: `WorkflowYield` exception removed; yields are now surfaced via `WorkflowExecutionResult` and the `on_workflow_yield` context hook (previously `on_workflow_yield` received a `WorkflowYield` exception, now it receives `partial_output` and `node_yields` directly) (#84)
- `on_node_start` hook now receives the fully type-cast input instead of the raw pre-cast input (#81)

### Fixed

- `Data` helper methods (`to_dict`, `to_value_schema`, `field_annotations`, `only_field`) moved to module-level functions (`get_data_dict`, `get_data_schema`, `get_field_annotations`, `get_only_field`) to eliminate the risk of user-defined field names shadowing them (#81)
- `BaseValueSchema.value_type` alias (`x-value-type`) now handled via explicit serializer/validator instead of Pydantic field aliases, fixing pyright errors (#83)
- Fixed pyright errors in constrained sequence and map value builders (#83)

## [2.0.0rc4] - 2026-02-25

### Added

- `on_workflow_yield` context hook called when a workflow raises `WorkflowYield`; receives `partial_output` from nodes that completed before the yield (#79)
- `node_yields` parameter on `on_workflow_error` hook to expose any `ShouldYield` exceptions collected before the error (#79)
- `AddNode` is now variadic: accepts any number of inputs (≥2) via a `num_arguments` parameter, with input fields named using an infinite alphabetic sequence (`a`, `b`, …, `z`, `aa`, `ab`, …) (#80)
- Titles and descriptions on all built-in node input, output, and parameter fields for non-technical display (#78)

### Changed

- Error state takes precedence over yield state in `ParallelExecutionAlgorithm` CONTINUE mode: `on_workflow_error` is called instead of `on_workflow_yield` when both occur (#79)

### Fixed

- `ParallelExecutionAlgorithm` CONTINUE mode no longer raises a spurious `UserException` for missing output when errors are present; partial output is computed directly and forwarded to `on_workflow_error` (#79)

## [2.0.0rc3] - 2026-02-23

### Added

- `ShouldYield` / `WorkflowYield` control-flow signals for nodes that dispatch external work and cannot return a value in the current execution (#77)
- `on_node_yield(node, input, exception)` context hook, called once per yielded node before `WorkflowYield` is raised (#77)
- `on_node_expand` context hook called when a node's `run()` returns a `Workflow` instead of a `DataMapping` (#74)
- Constrained Value subclasses: `build_value_cls()` on primitive schema classes now enforces JSON Schema keywords (`minimum`, `maxLength`, `minItems`, etc.) at runtime via Pydantic `Field` constraints (#76)
- `x-value-type` JSON Schema extension field for stable Value type detection; `title` retained as a backwards-compatible fallback (#76)

### Fixed

- `$defs` key collisions when multiple constrained variants of the same base Value type appear in a single `DataValue` schema (#76)
- Bug in `ParallelExecutionAlgorithm` where yielded nodes were missing from the ready-node exclusion filter, which would have caused an infinite re-dispatch loop (#77)

## [2.0.0rc2] - 2026-02-13

### Added

- Adaptive `ForEachNode` wiring based on inner workflow I/O (#72)
- `FieldSchemaMappingValue` convenience data type for string-field schema mappings (#71)
- First-class support for CSV, DocX, and Markdown file types (#69)
- Iterable APIs and typed `extend()` method for registries (#64)
- Comprehensive tests for round-trip type (de)serialization and failure cases (#73)

### Changed

- Schemas now allow extra fields (#70)
- Updated `cryptography` dependency from 46.0.3 to 46.0.5

## [2.0.0rc1] - 2025-02-05

### Added

- `WorkflowEngine` class with node and workflow deserialization capabilities
- Execution capabilities to `WorkflowEngine`

### Changed

- **BREAKING**: Migrated workflow format from `InputEdge`/`OutputEdge` to `InputNode`/`OutputNode`
- Moved node/edge validation from `Workflow` to `WorkflowEngine`
- Updated examples and documentation for new `InputNode`/`OutputNode` format

## [1.2.0rc1] - 2025-02-01

### Added

- Generic `ModelValue[M]` type for arbitrary Pydantic models
- `ExtractionResultValue` type
- Comprehensive tests for `NodeRegistry` implementations
- Coding best practices to CLAUDE.md about explicit methods vs dunder overrides

### Changed

- Refactored `ValueRegistry` with builder pattern and comprehensive tests
- Updated codebase to use new `ValueRegistry` API

### Fixed

- Pytest warning by renaming `TestValue` to `ExampleValue`

## [1.1.0rc1] - 2025-01-30

### Added

- Workflow migration utilities for safely loading and migrating workflows (`load_workflow_with_migration`, `clean_edges_after_migration`)
- Typecasts from `JSONValue` to primitive types (`NullValue`, `BooleanValue`, `IntegerValue`, `FloatValue`)
- Optional `input_type` and `output_type` fields on `Workflow` for explicit type declarations
- Logging for previously unlogged exception handlers
- Project documentation: getting started guide, architecture overview, node reference, value types, execution, contexts

### Fixed

- `NodeExpansionException` property setter bug
- Unlogged exceptions in execution error handlers now produce proper log output

### Changed

- Version bump from `1.0.0rc2` to `1.1.0rc1`
- Documentation URL updated to point to GitHub docs

## [1.0.0rc2] - 2025-01-15

### Changed

- Converted optional dependencies (`pyright`, `pytest`, `ruff`, etc.) into dev dependencies
- Updated to Python 3.12+ minimum
- Made type checking non-blocking in CI
- Improved release script

## [1.0.0rc1] - 2025-01-10

### Added

- PyPI publishing via GitHub Actions
- Node retry system with exponential backoff (`ShouldRetry`, `RetryTracker`)
- Rate limiting per node type (`RateLimitConfig`, `RateLimiter`, `RateLimitRegistry`)
- Node versioning and migration system (`Migration`, `MigrationRegistry`, `MigrationRunner`)
- Parallel node execution algorithm (`ParallelExecutionAlgorithm`) with eager dispatch
- Value typecasting graph visualization in README

### Changed

- Registration logs changed from INFO to DEBUG level
- Migrated from Poetry to uv for dependency management

## [0.3.3] - 2024-12-20

### Added

- Release script for streamlined publishing

## [0.3.2] - 2024-12-15

### Added

- JSON type support
- CLAUDE.md for Claude Code guidance

### Fixed

- Double-typecast issue with Files to JSONFile

## [0.3.1] - 2024-12-10

### Added

- MIME type support for file values
- Iteration and property accessors on collection types to reduce `.root` usage
- `__getitem__` access on `SequenceValue` and `StringMapValue`
- Direct equality comparison with Values

### Fixed

- MIME type inconsistencies
- Type inconsistencies in file handling
- Missing exports

## [0.3.0] - 2024-12-01

### Added

- `ForEachNode` for workflow iteration over sequences
- `IfNode` and `IfElseNode` for conditional branching
- Composite node system (`ExpandSequenceNode`, `GatherSequenceNode`, `ExpandMappingNode`, `GatherMappingNode`, `ExpandDataNode`, `GatherDataNode`)
- Serializable metadata for node types
- Input/output schemas on nodes
- Support for type unions in JSON schemas

### Changed

- Require semantic versioning in node type definitions

## [0.2.0] - 2024-11-15

### Added

- Asynchronous workflow execution
- Value type casting system (async)
- Error handling with partial results (`WorkflowErrors`)

### Changed

- All node I/O now uses Value types
- Workflows are fully asynchronous

## [0.1.x] - 2024-10-01

### Added

- Initial workflow engine implementation
- Core types: `Node`, `Workflow`, `Edge`, `Context`, `Value`, `Data`
- Storage backends: `SupabaseContext`, `LocalContext`, `InMemoryContext`
- Basic arithmetic, constant, text, and error nodes
- Topological execution algorithm

[2.0.0rc2]: https://github.com/aceteam-ai/workflow-engine/compare/v2.0.0rc1...v2.0.0rc2
[2.0.0rc1]: https://github.com/aceteam-ai/workflow-engine/compare/v1.2.0rc1...v2.0.0rc1
[1.2.0rc1]: https://github.com/aceteam-ai/workflow-engine/compare/v1.1.0rc1...v1.2.0rc1
[1.1.0rc1]: https://github.com/aceteam-ai/workflow-engine/compare/v1.0.0rc2...v1.1.0rc1
[1.0.0rc2]: https://github.com/aceteam-ai/workflow-engine/compare/v1.0.0rc1...v1.0.0rc2
[1.0.0rc1]: https://github.com/aceteam-ai/workflow-engine/compare/v0.3.3...v1.0.0rc1
[0.3.3]: https://github.com/aceteam-ai/workflow-engine/compare/v0.3.2...v0.3.3
[0.3.2]: https://github.com/aceteam-ai/workflow-engine/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/aceteam-ai/workflow-engine/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/aceteam-ai/workflow-engine/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/aceteam-ai/workflow-engine/compare/v0.1.0...v0.2.0
