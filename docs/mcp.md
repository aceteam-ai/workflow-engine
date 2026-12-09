# MCP server

`wengine-mcp` exposes the engine to any MCP-speaking harness (Claude Code,
Codex, OpenCode, Claude Desktop, Cursor, …). The coding harness is the UI: the
model lists nodes, validates a graph, runs it, and reads the output and per-node
status as JSON.

The server is optional; the core package is unchanged until you install the
extra.

## Install

```bash
# Global CLI install (recommended)
uv tool install "aceteam-workflow-engine[mcp]"

# or with pipx
pipx install "aceteam-workflow-engine[mcp]"

# or run without installing
uvx --from "aceteam-workflow-engine[mcp]" wengine-mcp
```

With `uvx`, use the full `uvx --from … wengine-mcp` command in the client
configuration below instead of `wengine-mcp`.

## Connect a harness

Every client runs the same stdio command; only the registration step differs.

| Client | Register |
| --- | --- |
| Claude Code | `claude mcp add wengine -- wengine-mcp` |
| Codex | `codex mcp add wengine -- wengine-mcp` |
| OpenCode | `opencode mcp add wengine -- wengine-mcp` |
| VS Code | `code --add-mcp '{"name":"wengine","command":"wengine-mcp"}'` |
| Claude Desktop | add the JSON below to `claude_desktop_config.json` |
| Cursor | add the JSON below to `~/.cursor/mcp.json` |
| Windsurf / Devin Desktop | add the JSON below to `~/.codeium/windsurf/mcp_config.json` |
| Any stdio client | run `wengine-mcp` |

Claude Code registers in local (project) scope by default; add `-s user` for
every project. OpenCode writes a project config; add `--global` for every
project.

```json
{
  "mcpServers": {
    "wengine": {
      "command": "wengine-mcp"
    }
  }
}
```

Start a new client session after registering; MCP servers are loaded at
startup.

## Engine configuration

The server uses the nearest `engine.yaml` above its working directory. With
none, it exposes the engine's **built-in nodes**, which is enough to run the
shipped examples and any workflow made of built-ins. Run artifacts go under
`<temp>/wengine-mcp-<user>` by default.

To choose a project explicitly, point the server at its `engine.yaml`:

```bash
wengine-mcp --engine-yaml /path/to/project/engine.yaml
```

or set `WENGINE_ENGINE_YAML`. Create one with `wengine init`; see
[Node Distribution](node-distribution.md) for installing node packages.

`--run-dir` (or `WENGINE_MCP_RUN_DIR`) changes where workflow artifacts are
written. Each run gets its own subdirectory, returned as `run_dir`.

## Tools

All tools return JSON. Errors are returned as `{"ok": false, "error": "..."}`
so the model can correct the graph without a failed tool call.

### `list_node_types`

```json
{"query": "add"}
```

Lists available node types, with the active engine source and node count.

### `describe_node`

```json
{"node_type": "Add", "params": {"num_arguments": 3}}
```

Returns the node's parameter schema and its resolved input/output ports. Pass
`params` for nodes whose ports depend on their configuration (`Add`, `ForEach`,
`APICall`, …).

### `validate_workflow`

```json
{"workflow": { "input_node": { "...": "..." }, "inner_nodes": [], "output_node": { "...": "..." }, "edges": [] }}
```

Validates the DAG and returns the workflow's input and output schemas. Run this
before `run_workflow`; it catches type mismatches and missing edges without
executing anything.

### `run_workflow`

```json
{"workflow": { "...": "..." }, "input": {"c": -256}}
```

Executes the workflow and returns:

```json
{
  "ok": true,
  "status": "success",
  "output": {"sum": 1811},
  "errors": {"workflow_errors": [], "node_errors": {}},
  "node_yields": {},
  "nodes": [
    {"id": "a", "type": "ConstantInteger", "status": "ok", "attempts": 1, "duration_ms": 0.1, "output": {"value": 42}},
    {"id": "a+b", "type": "Add", "status": "ok", "attempts": 1, "duration_ms": 0.2, "output": {"sum": 2067}}
  ],
  "run_dir": "/tmp/wengine-mcp-alice/6f1c…",
  "duration_ms": 1.4
}
```

`nodes` includes nested steps from `ForEach`/`Filter`/`IfElse` with namespaced
ids (`each/element_0/llm`), so a model can report exactly what ran. A node's
`status` is `ok`, `error`, `yielded`, or `not_run` (skipped after an upstream
failure).

## Workflow JSON

A workflow is a DAG:

```json
{
  "input_node": {"id": "input", "type": "Input", "params": {"fields": {"c": {"type": "number"}}}},
  "inner_nodes": [
    {"id": "a", "type": "ConstantInteger", "params": {"value": 42}},
    {"id": "sum", "type": "Add", "params": {}}
  ],
  "output_node": {"id": "output", "type": "Output", "params": {"fields": {"sum": {"type": "number"}}}},
  "edges": [
    {"source_id": "input", "source_key": "c", "target_id": "sum", "target_key": "a"},
    {"source_id": "a", "source_key": "value", "target_id": "sum", "target_key": "b"},
    {"source_id": "sum", "source_key": "sum", "target_id": "output", "target_key": "sum"}
  ]
}
```

Schemas use the compact `x-value-type` form (`{"x-value-type": "StringValue"}`),
sequences with `{"type": "array", "items": …}`, and objects with
`additionalProperties` or `properties`. See [Values](values.md).

## Security

Running a workflow executes the nodes mapped in the engine:

- The built-in set is fixed and ships with the package.
- An `engine.yaml` may map nodes from installed packages, which is arbitrary
  code execution by design — the same trust boundary as `pip install`.
- File paths and node ids are confined to the run directory. The server
  rejects absolute paths, `..` segments and symlinks that point outside it,
  so a workflow written by a model cannot read or write your other files
  through the built-in file nodes. Nodes from an `engine.yaml` package can
  still do anything their code does.
- The default run directory is per user (`<temp>/wengine-mcp-<user>`), created
  with mode 0700.

The server itself is stdio-only; it opens no network listener.

## Troubleshooting

**The client shows the server as failed.** Run `wengine-mcp` in a terminal: it
prints a startup error to stderr and exits. The usual causes are a missing
`wengine-mcp` command (client `PATH` differs from your shell) and an
`--engine-yaml` path that does not exist. Use an absolute path in the client
configuration, or `uvx --from …` so no global install is needed.

**The server is configured but never starts.** Some GUI clients only start MCP
servers after you sign in or open their chat view (Claude Desktop and VS Code
behave this way). Start a chat once, then check the client's MCP log or process
list.

**Unknown node type.** The node is not mapped in the active engine. Either use a
built-in, or create/point at an `engine.yaml` that maps it
(`wengine install …`).

**Where did run files go?** The `run_dir` field in the `run_workflow` response;
override the base with `--run-dir` or `WENGINE_MCP_RUN_DIR`.
