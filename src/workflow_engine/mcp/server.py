"""`wengine-mcp` — a stdio MCP server for the workflow engine.

The server exposes four tools: list node types, describe one node's params and
ports, validate a workflow, and run it. All tools return JSON.

By default the server exposes the engine's built-in nodes and runs workflows
with a local context under the system temp directory. Point it at an
`engine.yaml` (``--engine-yaml`` or ``WENGINE_ENGINE_YAML``) to use nodes from
installed packages instead.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.types import ToolAnnotations
except ModuleNotFoundError as exc:  # pragma: no cover - depends on install
    if exc.name != "mcp" and not (exc.name or "").startswith("mcp."):
        raise
    raise SystemExit(
        "wengine-mcp needs the optional 'mcp' extra. Install it with:\n"
        '  pip install "aceteam-workflow-engine[mcp]"'
    ) from exc

from workflow_engine import __version__
from workflow_engine.mcp.runtime import EngineRuntime

INSTRUCTIONS = """\
Workflow Engine MCP server.

A workflow is a JSON DAG:
{"input_node": {...}, "inner_nodes": [...], "output_node": {...}, "edges": [...]}

Work in this order:
1. list_node_types to see what is available.
2. describe_node for a type's parameter schema and resolved input/output ports.
3. validate_workflow to check the graph and read its input/output schemas.
4. run_workflow with an input object; the result includes output, errors,
   per-node status, and the run directory.

Built-in nodes are exposed when no engine.yaml is found. The server uses the
nearest engine.yaml above its working directory, or --engine-yaml /
WENGINE_ENGINE_YAML to choose one explicitly.
All tools return JSON.
"""

_READ_ONLY = ToolAnnotations(read_only_hint=True)
_RUN = ToolAnnotations(read_only_hint=False)


def create_server(runtime: EngineRuntime) -> MCPServer:
    """Build the MCP server around a ready runtime."""
    server = MCPServer(
        "wengine",
        title="Workflow Engine",
        description="List, validate and run Workflow Engine DAGs.",
        instructions=INSTRUCTIONS,
    )

    @server.tool(annotations=_READ_ONLY)
    async def list_node_types(query: str = "") -> dict[str, Any]:
        """List available node types, optionally filtered by a search string."""
        return await runtime.list_nodes(query)

    @server.tool(annotations=_READ_ONLY)
    async def describe_node(
        node_type: str,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Show a node type's parameter schema and resolved input/output ports.

        Pass params when a node's ports depend on its configuration (for
        example Add with num_arguments=3, or APICall with input parameters).
        """
        return await runtime.describe_node(node_type, params)

    @server.tool(annotations=_READ_ONLY)
    async def validate_workflow(workflow: dict[str, Any]) -> dict[str, Any]:
        """Validate a workflow and return its resolved input/output schemas."""
        return await runtime.validate_workflow(workflow)

    @server.tool(annotations=_RUN)
    async def run_workflow(
        workflow: dict[str, Any],
        input: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute a workflow and return output, errors and per-node status."""
        return await runtime.run_workflow(workflow, input)

    return server


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value) if value else None


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="wengine-mcp",
        description="Run the Workflow Engine MCP server over stdio.",
    )
    parser.add_argument(
        "--engine-yaml",
        type=Path,
        metavar="PATH",
        help=(
            "Engine project file to load. Defaults to WENGINE_ENGINE_YAML, "
            "then the nearest engine.yaml above the working directory, then "
            "the built-in node set."
        ),
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        metavar="PATH",
        help=(
            "Directory for workflow run artifacts. Defaults to "
            "WENGINE_MCP_RUN_DIR or <temp>/wengine-mcp."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    engine_yaml = args.engine_yaml or _env_path("WENGINE_ENGINE_YAML")
    run_dir = args.run_dir or _env_path("WENGINE_MCP_RUN_DIR")
    try:
        runtime = asyncio.run(
            EngineRuntime.create(engine_yaml=engine_yaml, run_dir=run_dir)
        )
    except Exception as exc:
        print(f"wengine-mcp: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    create_server(runtime).run("stdio")


if __name__ == "__main__":
    main()
