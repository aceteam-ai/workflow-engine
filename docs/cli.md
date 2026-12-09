# Workflow Engine `wengine` CLI

For MCP-speaking harnesses, the same engine is available as an optional stdio
server — see [MCP server](mcp.md).

## The engine project (`engine.yaml`)

`wengine` operates on a single engine project, defined by an `engine.yaml` file (its `nodes:` map is the set of available node types — see docs/node-distribution.md). Every command that builds an engine — everything under `schema`, `node`, the read/run subcommands of `workflow`, and `verify` — discovers that file by **walking up from the current directory to the nearest `engine.yaml`** (the standard package-manager search). There is no override flag and no machine-global config: you run `wengine` from inside (or below) the project directory, exactly like `git` or `uv`.

If no `engine.yaml` is found on the walk up, those commands fail with an error pointing at `wengine init`. Commands that only write a file (`workflow init`) or create the project (`wengine init`) do not require an existing `engine.yaml`. Users edit `engine.yaml` directly — the CLI has no per-key edit operations for it.

### `wengine init`

Creates an `engine.yaml` in the current directory, its `nodes:` map seeded with one explicit entry per built-in node. In standalone mode it also creates the `pyproject.toml` that backs the project's environment. Errors if an `engine.yaml` already exists.

### `wengine install [<target>] [--only NODE]... [--as NAME] [--prefix P]`

Installs a node-source distribution and maps its nodes into `engine.yaml` (roughly `uv add <target>` plus a name-map edit). `--only` maps just the named node(s); `--as` renames a single `--only` node; `--prefix` mounts the bundle under a `P:<Name>` namespace. An explicit entry that already maps a name to a different distribution is an error — remove it first; `wengine` never overwrites a mapping. With no `<target>`, it syncs the environment to `uv.lock` (rebuilds a checkout). See docs/node-distribution.md for the full flow.

### `wengine uninstall <name>` / `wengine uninstall --dist <name>`

Removes a node mapping and reconciles `pyproject.toml` — the inverse of `install`. By node name, it drops that name's explicit entry; the distribution stays installed if other entries still reference it (its extras are re-narrowed to the union of the still-mapped nodes), otherwise it is `uv remove`d. `--dist <name>` removes every entry for a distribution at once (explicit entries plus its membership in any glob) and then uninstalls it.

## `wengine schema`

### `wengine schema list`

Lists all registered value types.

Only **concrete** value types are listed — generic base types like `SequenceValue` and `StringMapValue` are intentionally excluded because they aren't directly instantiable on their own.

To reference a concrete type from a workflow or node parameter, wrap its name in `x-value-type`:

```json
{"x-value-type": "JSONValue"}
```

For generic types, compose them with the standard JSON Schema shape and put `x-value-type` on the inner Value:

```json
{"type": "array", "items": {"x-value-type": "StringValue"}}
{"type": "object", "additionalProperties": {"x-value-type": "IntegerValue"}}
```

#### Composite object schemas

Objects with heterogeneous fields use the standard `properties` form. Each property is itself a schema (either an `x-value-type` reference or a generic composition). The engine synthesizes a `DataValue[<Title>]` class from the schema:

```json
{
  "type": "object",
  "title": "Person",
  "description": "A user record.",
  "required": ["name", "age", "tags", "meta"],
  "properties": {
    "name": {"x-value-type": "StringValue", "title": "Full Name", "description": "The full legal name."},
    "age":  {"x-value-type": "IntegerValue", "title": "Age", "description": "Age in years."},
    "tags": {"type": "array", "items": {"x-value-type": "StringValue"}, "title": "Tags", "description": "Free-form tags."},
    "meta": {"x-value-type": "JSONValue", "title": "Metadata", "description": "Arbitrary metadata."}
  }
}
```

#### `title` and `description`

Both are surfaced to end users (and to agents constructing inputs), so write them for a non-technical audience.

- **At the top level of an object schema**, `title` becomes the synthesized class name (`DataValue[<title>]`) — keep it a valid identifier (e.g. `"Person"`, not `"A Person"`).
- **On a property**, `title` is a short human label (title case, e.g. `"Full Name"`) and `description` is a noun phrase starting with "The" (e.g. `"The full legal name."`).
- On generic composites (`array`, `object`), `title`/`description` apply to the *outer* shape; the inner item schema gets its own `title`/`description`.

#### `required` is strongly recommended

JSON Schema treats absent properties as optional, but most `Value` types (e.g. `StringValue`, `IntegerValue`) are non-nullable — an absent value defaults to `null` and will fail validation. **Always list every property that isn't truly optional in `required`.** Omitting `required` for a non-nullable property will produce a class that can never validate successfully.

Use `wengine schema check <schema>` to expand any of these into a fully-resolved schema, and `wengine schema parse <schema> <value>` to check whether a given JSON value matches.

#### Reading expanded schemas

Commands that emit schemas (`schema check`, `node check`, `workflow check`) return **fully-expanded JSON Schemas** rather than the compact `x-value-type` form. They follow standard JSON Schema with a few conventions worth knowing:

- **Top-level `title`** is the synthesized class name (e.g. `SumNodeInput`, `DataValue[Person]`). It is descriptive, not addressable — don't rely on it for type identity.
- **Properties use `$ref`** into the schema's `$defs` block. To read a property's type, look up its `$ref` target in `$defs`.
- **Inside `$defs`**, each entry's `title` is the canonical Value type name. Concrete types appear as their bare name (e.g. `"StringValue"`); generic types appear as `"<Generic>[<Arg>]"` (e.g. `"SequenceValue[FloatValue]"`).
- **`$defs` keys** are mangled identifiers (e.g. `SequenceValue_FloatValue_`) — those are internal addresses, not user-facing names. Always read the def's `title`, not its key.
- **`required`** on each object lists fields that must be supplied. Anything not in `required` is optional with default `null`.
- **`additionalProperties: false`** is set on synthesized object schemas — extra fields will be rejected.

Example: `wengine node check Sum` returns an `input_schema` whose `values` property `$ref`s `#/$defs/SequenceValue_FloatValue_`. Looking up that def yields `{"title": "SequenceValue[FloatValue]", "type": "array", "items": {"$ref": "#/$defs/FloatValue"}}` — i.e. an array of `FloatValue`. To construct an input for this node, use the compact form `{"values": [1.0, 2.5, 3.0]}`; the engine will validate it against the expanded schema.

#### Type casting between Values

The engine has a registry of casts between `Value` types. When a workflow runs, the engine **implicitly casts** between non-identical-but-compatible types at edge boundaries — there is no need to insert an intermediate "convert" node. For example, an `IntegerValue` source can flow into a `FloatValue` input, and a `StringValue` source can flow into a `JSONValue` input (assuming the relevant casts are registered). The same casting rules govern `Value`-to-`Value` validation when constructing inputs from the compact `x-value-type` form.

Practical consequences for `workflow edit`:

- `wengine workflow edit possible-edges <handle>` returns the **full transitive cast closure**, not just exact-type matches. If a counterpart appears in the list, the edge is wireable as-is.
- If `wengine workflow edit add-edge` rejects an edge with `"<src> is not assignable to <tgt>"`, no cast path exists between those types. Either insert an intermediate node that bridges them, or query `possible-edges` from the *target* side to discover which sources are reachable.

### `wengine schema check <schema>`

Uses the engine's validation powers to validate an aliased JSON schema type (e.g. `{"x-value-type": "JSONValue"}`, `{"type": "array", "items": {"x-value-type": "StringValue"}}`) and return a full schema.

### `wengine schema parse <schema> <value>`

Checks whether the given JSON string value can be deserialized as something matching the given schema.

## `wengine node`

### `wengine node list`

Lists all available node types according to the config.

### `wengine node info <name>`

Provides detailed information about the single node type.

### `wengine node check <name> <params>`

Validate a single node. On success, prints the node's resolved input and output schemas (so callers know what `node run` will accept and produce).

### `wengine node run <name> <params> <input>`

Run a single node.

## `wengine workflow`

### `wengine workflow init <path>`

Create a blank workflow and store it at `path`. Pass `--force` to overwrite an existing file. (Template support is planned but not yet implemented.)

### `wengine workflow edit <subcommand> <path> ...`

Apply an edit to the workflow stored at `path`. Each edit reloads the file, applies the change, runs full workflow validation, and saves the result back to `path` only if validation succeeds. On failure the file is left untouched.

When a schema-changing edit (`update-node` or `update-field`) makes an existing edge type-incompatible, the edge is dropped automatically and a warning is printed to stderr. This keeps the workflow valid while making the cost of the schema change visible.

#### `wengine workflow edit add-node <path> <name> <id> [params]`

Append a new node of type `<name>` with id `<id>` to `inner_nodes`. `params` is a JSON literal, `@file.json`, or `-` for stdin (defaults to `{}`). Rejects `Input`/`Output` node types — every workflow has exactly one of each, so they can't be added as inner nodes; use `update-node` / `add-field` / `update-field` to modify the existing ones.

#### `wengine workflow edit update-node <path> <id> <params>`

Replace the params of an existing node, preserving its type and id. Use this to retune the params of an inner node, or to swap out an entire `fields` dict on the input or output node in one shot. Works on input, output, and inner nodes alike.

#### Field-level convenience commands (input/output nodes only)

For incremental edits to the input or output node's `fields`, three convenience subcommands operate on a single field at a time. The handle is `nodeId.fieldName`. They reject inner nodes — for those, use `update-node`.

- `wengine workflow edit add-field <path> <handle> <schema>` — add a new field. Errors if the field already exists.
- `wengine workflow edit update-field <path> <handle> <schema>` — replace an existing field's schema. Errors if the field doesn't exist.
- `wengine workflow edit remove-field <path> <handle>` — remove a field and any edges that reference it.

#### `wengine workflow edit remove-node <path> <id>`

Remove an inner node and any edges that touch it. Refuses to remove the workflow's input or output node.

#### `wengine workflow edit add-edge <path> <source> <target>`

Add an edge `source -> target`, where each side is formatted as `nodeId.handle`. The source handle may use a dotted path (e.g. `node.struct.field`) to address a nested output field; the target handle must be a single segment. Type compatibility is enforced by the validation step.

#### `wengine workflow edit remove-edge <path> <source> <target>`

Remove the edge `source -> target`. Errors if no matching edge exists.

#### `wengine workflow edit possible-edges <path> <nodeId>.<handle>`

For the given handle (an output or input on the named node), list all compatible counterparts on other nodes. Uses `Value.can_cast_to` to determine compatibility. Already-wired inputs are excluded (each input takes one source). Doesn't modify the workflow.

### `wengine workflow check <path>`

Loads the workflow at `path`, validates it, and prints its overall input and output schemas. (A future iteration will accept an inline JSON payload that is validated and saved back to `path` if successful.)

### `wengine workflow describe <path>`

Print a structured summary of the workflow stored at `path` without executing it. Intended as the primary read-only inspection command for both humans and agents — avoids re-parsing the workflow JSON to answer common questions.

Current output includes:

- **Nodes**: for each node, its `id`, type name, and parameter values.
- **Edges**: list of `sourceNodeId.handle -> targetNodeId.handle` connections.
- **Inferred I/O**: the workflow's overall input and output schemas.
- **Execution order**: topological generations of node IDs (each generation can run in parallel).

Future work (not yet emitted):

- **Metadata**: workflow name, version, and top-level annotations.
- **Warnings**: dangling handles, unreachable nodes, or nodes whose params reference inputs that aren't provided by the workflow input schema. Non-fatal — `check` is the command that fails on these.
- Resolved-parameter views that distinguish references to upstream outputs from literals.

Supports `--json` for machine-readable output (stable shape, suitable for agent consumption) and a default human-readable rendering.

Workflow editing and `describe` operate on typed drafts: they resolve node
schemas and check existing edges while allowing required ports to remain
unconnected. `workflow check`, `verify`, and `workflow run` require every
required input on inner nodes and the output node to have an incoming edge.
Fields with defaults (including default factories) may remain unconnected;
allowing null does not by itself make a field optional.

### `wengine workflow run <path> <input>`

Run a workflow by loading it from `path`.

## `wengine verify <path>`

Re-typechecks a single workflow file against the current `engine.yaml` node map.

This is the operator's check after editing `engine.yaml`: remapping a node name to a different distribution or version, or bumping that distribution, silently changes the code behind a `type` without changing the workflow that uses it. If the new node no longer satisfies the old type signature, the workflow breaks at load — `verify` surfaces that. It prints `ok` on success, and exits non-zero with the error if the workflow fails to validate.
