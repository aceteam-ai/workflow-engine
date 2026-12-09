# AceTeam Workflow Engine

[![PyPI version](https://img.shields.io/pypi/v/aceteam-workflow-engine)](https://pypi.org/project/aceteam-workflow-engine/)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/downloads/)
[![License: Elastic License 2.0](https://img.shields.io/badge/license-Elastic%20License%202.0-blue)](LICENSE)

A powerful, modular workflow orchestration system designed for composing complex computational tasks from smaller, configurable steps. This engine powers the workflow functionality in [AceTeam.ai](https://aceteam.ai/workflow-engine).

## Overview

The Workflow Engine enables you to:

- Define workflows as directed acyclic graphs (DAGs)
- Chain node-based tasks with type-safe data passing
- Persist and retrieve node outputs using various storage backends
- Execute workflows programmatically or via API

## Installation

```bash
pip install aceteam-workflow-engine
```

### Claude Code skill (optional)

The `wengine` skill is distributed through the [AceTeam marketplace](https://github.com/aceteam-ai/marketplace) (its source lives here, in [`plugins/wengine/`](plugins/wengine)). If you use Claude Code, install it so Claude can help you explore, compose, validate, and run workflows:

```text
/plugin marketplace add aceteam-ai/marketplace
/plugin install wengine@aceteam
```

### MCP server (optional)

`wengine-mcp` exposes the engine to MCP-speaking harnesses — Claude Code, Codex,
OpenCode, Claude Desktop, Cursor, and any other stdio MCP client. The model can
list node types, validate workflows, and run them with per-node status.

```bash
uv tool install "aceteam-workflow-engine[mcp]"
claude mcp add wengine -- wengine-mcp   # or: codex mcp add wengine -- wengine-mcp
```

It uses the nearest `engine.yaml` (and its installed node packages), falling
back to the built-in nodes when there is none. Pass `--engine-yaml` or set
`WENGINE_ENGINE_YAML` to choose a project explicitly. See
[MCP server](docs/mcp.md) for every client and the tool reference.

## Example

```python
import asyncio

from workflow_engine import IntegerValue, Workflow
import workflow_engine.nodes
from workflow_engine.contexts import LocalContext
from workflow_engine.execution import TopologicalExecutionAlgorithm

context = LocalContext()
algorithm = TopologicalExecutionAlgorithm()

# Load and run a workflow
with open("examples/addition.json") as f:
    workflow = Workflow.model_validate_json(f.read())

result = asyncio.run(algorithm.execute(
    context=context,
    workflow=workflow,
    input={"c": IntegerValue(-256)},
)) # {'sum': 1811}
```

Check the `examples` directory for more sample workflows in JSON form:

- [`addition.json`](./examples/addition.json): basic arithmetic operations
- [`append.json`](./examples/append.json): text file manipulation
- [`error.json`](./examples/error.json): graceful error handling

## Key Features

### Core Functionality

- **Graph-Based Execution**: Workflows are executed as DAGs with automatic dependency resolution
- **Type-Safe Data Flow**: Data passing between nodes is validated using MIME types
- **Flexible Storage**: Supports multiple storage backends (Supabase, Local, In-Memory)
- **Error Handling**: Robust error propagation and logging system
- **Versioning**: Built-in support for workflow versioning

### Workflow Structure

Workflows are defined as JSON with:

- **input_node**: Defines the workflow's input schema using `InputNode`
- **inner_nodes**: The processing nodes that perform computations
- **output_node**: Defines the workflow's output schema using `OutputNode`
- **edges**: Connect node outputs to inputs (including to/from input/output nodes)

### Node Types

- **InputNode**: Special node defining workflow input fields and their types
- **OutputNode**: Special node defining workflow output fields and their types
- **Processing Nodes**: Execute computational tasks with configurable parameters

### Storage Backends

- **Supabase**: Primary storage backend for production use
- **Local**: File-system based storage for development
- **In-Memory**: Lightweight storage for testing

### Value Type Casting

The workflow engine supports automatic type casting between Value types. The graph below shows all available casting paths:

![Value Typecasting Graph](docs/typecast_graph.svg)

Registered concrete types only; arrows indicate possible casts. Generic types
(`Result`, `SequenceValue`, `StringMapValue`, `DataValue`, `ModelValue`) follow
the [parameter-dependent rules](docs/values.md#generic-cast-rules).

Value types serialize to JSON Schema for validation and type resolution. See [Values](docs/values.md#value-schemas-and-type-resolution) for how the schema system works and limitations around deeply nested generics.

## Architecture

```text
src/workflow_engine/
├── contexts/          # Storage backend implementations
│   ├── in_memory.py   # In-memory storage
│   └── local.py       # Local file system storage
├── core/              # Core workflow components
│   ├── context.py     # Execution context
│   ├── data.py        # Data handling
│   ├── edge.py        # Edge definitions
│   ├── execution.py   # Execution logic
│   ├── file.py        # File handling
│   ├── node.py        # Node base classes
│   └── workflow.py    # Workflow definitions
├── execution/         # Execution strategies
│   └── topological.py # DAG-based execution
├── nodes/             # Node implementations
│   ├── arithmetic.py  # Math operations
│   ├── constant.py    # Constant values
│   ├── json.py        # JSON operations
│   └── text.py        # Text operations
└── utils/             # Helper utilities
```

## Development

### Setup

```bash
# Using uv (recommended)
uv sync
uv run pre-commit install
```

### Testing

```bash
uv run pytest  # Runs both unit and integration tests
```

## Documentation

- [Getting Started](docs/getting-started.md) - Installation and first workflow
- [Architecture](docs/architecture.md) - Module structure and design decisions
- [Nodes](docs/nodes.md) - Built-in node reference
- [Values](docs/values.md) - Value type system and casting rules
- [Execution](docs/execution.md) - Execution algorithms, retry, and rate limiting
- [Contexts](docs/contexts.md) - Storage backends and lifecycle hooks
- [Migrations](docs/MIGRATIONS.md) - Node versioning and migration system
- [Workflow Loading](docs/WORKFLOW_LOADING.md) - Safe workflow loading with migration
- [CLI](docs/cli.md) - The `wengine` command-line reference
- [MCP server](docs/mcp.md) - Use the engine from Claude Code, Codex, OpenCode, and other MCP clients
- [Node Distribution](docs/node-distribution.md) - Installing nodes from packages, git, and paths via `engine.yaml`
- [Examples](./examples)
- [Changelog](CHANGELOG.md)
- [Contributing](CONTRIBUTING.md)

## Contributing

We welcome contributions! Please see our [Contributing Guide](CONTRIBUTING.md) for details.

## License

[Elastic License 2.0](LICENSE)

## About

This workflow engine is developed and maintained by [Adanomad Consulting](https://adanomad.com) and powers the workflow functionality in [AceTeam.ai](https://aceteam.ai). For commercial support or consulting, please contact us at [contact@adanomad.com](mailto:contact@adanomad.com).
