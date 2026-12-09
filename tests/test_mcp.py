"""Tests for the optional MCP server and its engine runtime."""

from __future__ import annotations

import json
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("mcp")

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from workflow_engine.mcp.runtime import DEFAULT_RUN_DIR, EngineRuntime, RecordingContext

REPO_ROOT = Path(__file__).resolve().parents[1]
ADDITION = json.loads((REPO_ROOT / "examples" / "addition.json").read_text())


@pytest.fixture
async def runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> EngineRuntime:
    # Do not let a developer's engine.yaml above the repo change the node set.
    monkeypatch.chdir(tmp_path)
    return await EngineRuntime.create(run_dir=tmp_path / "runs")


def _text(result: Any) -> str:
    return "".join(
        block.text for block in result.content if getattr(block, "type", "") == "text"
    )


@pytest.mark.unit
async def test_list_node_types(runtime: EngineRuntime):
    result = await runtime.list_nodes()
    assert result["ok"] is True
    assert result["engine"]["source"] == "builtin"
    assert result["count"] == len(result["nodes"])
    types = {node["type"] for node in result["nodes"]}
    assert {"Input", "Output", "Add", "ConstantInteger"} <= types


@pytest.mark.unit
async def test_list_node_types_query(runtime: EngineRuntime):
    result = await runtime.list_nodes("add")
    assert result["ok"] is True
    assert result["nodes"]
    for node in result["nodes"]:
        haystack = f"{node['type']} {node['display_name']} {node['description']}"
        assert "add" in haystack.lower()


@pytest.mark.unit
async def test_describe_node_resolves_dynamic_ports(runtime: EngineRuntime):
    result = await runtime.describe_node("Add", {"num_arguments": 3})
    assert result["ok"] is True
    assert set(result["input_schema"]["properties"]) == {"a", "b", "c"}
    assert "sum" in result["output_schema"]["properties"]
    assert result["parameter_schema"]


@pytest.mark.unit
async def test_describe_unknown_node(runtime: EngineRuntime):
    result = await runtime.describe_node("NotANode")
    assert result["ok"] is False
    assert "NotANode" in result["error"]


@pytest.mark.unit
async def test_validate_workflow(runtime: EngineRuntime):
    result = await runtime.validate_workflow(ADDITION)
    assert result["ok"] is True
    assert set(result["input_schema"]["properties"]) == {"c"}
    assert set(result["output_schema"]["properties"]) == {"sum"}


@pytest.mark.unit
async def test_validate_invalid_workflow(runtime: EngineRuntime):
    broken = deepcopy(ADDITION)
    broken["edges"][0]["target_key"] = "not_a_port"
    result = await runtime.validate_workflow(broken)
    assert result["ok"] is False
    assert result["error"]


@pytest.mark.unit
async def test_run_workflow(runtime: EngineRuntime):
    result = await runtime.run_workflow(ADDITION, {"c": -256})
    assert result["ok"] is True
    assert result["status"] == "success"
    assert result["output"] == {"sum": 1811}
    statuses = {node["id"]: node["status"] for node in result["nodes"]}
    assert statuses["output"] == "ok"
    assert Path(result["run_dir"]).is_dir()


@pytest.mark.unit
async def test_run_workflow_reports_node_errors(runtime: EngineRuntime):
    workflow = {
        "input_node": {
            "id": "input",
            "type": "Input",
            "params": {"fields": {"info": {"type": "string"}}},
        },
        "output_node": {
            "id": "output",
            "type": "Output",
            "params": {"fields": {}},
        },
        "inner_nodes": [
            {
                "id": "boom",
                "type": "Error",
                "params": {"error_name": "kaboom"},
            }
        ],
        "edges": [
            {
                "source_id": "input",
                "source_key": "info",
                "target_id": "boom",
                "target_key": "info",
            }
        ],
    }
    result = await runtime.run_workflow(workflow, {"info": "kaboom"})
    assert result["ok"] is False
    assert result["status"] == "error"
    assert "boom" in result["errors"]["node_errors"]
    assert "traceback" not in json.dumps(result["errors"])
    statuses = {node["id"]: node["status"] for node in result["nodes"]}
    assert statuses["boom"] == "error"


def _append_workflow(node_id: str = "append") -> dict[str, Any]:
    """Input(text, file) -> AppendToFile -> Output(file)."""
    return {
        "input_node": {
            "id": "input",
            "type": "Input",
            "params": {
                "fields": {
                    "text": {"x-value-type": "StringValue"},
                    "file": {"x-value-type": "TextFileValue"},
                }
            },
        },
        "inner_nodes": [
            {"id": node_id, "type": "AppendToFile", "params": {"suffix": ""}}
        ],
        "output_node": {
            "id": "output",
            "type": "Output",
            "params": {"fields": {"file": {"x-value-type": "TextFileValue"}}},
        },
        "edges": [
            {
                "source_id": "input",
                "source_key": "text",
                "target_id": node_id,
                "target_key": "text",
            },
            {
                "source_id": "input",
                "source_key": "file",
                "target_id": node_id,
                "target_key": "file",
            },
            {
                "source_id": node_id,
                "source_key": "file",
                "target_id": "output",
                "target_key": "file",
            },
        ],
    }


@pytest.mark.unit
@pytest.mark.parametrize("style", ["absolute", "dotdot", "symlink"])
async def test_run_workflow_cannot_touch_files_outside_run_dir(
    runtime: EngineRuntime, tmp_path: Path, style: str
):
    victim = tmp_path / "victim" / "rc.txt"
    victim.parent.mkdir()
    victim.write_text("orig")
    if style == "absolute":
        path = str(victim)
    elif style == "dotdot":
        # files/ sits at <runs>/<run_id>/files, so climb out of tmp_path too.
        path = "../" * 12 + str(victim).lstrip("/")
    else:
        link_dir = tmp_path / "links"
        link_dir.mkdir()
        (link_dir / "rc.txt").symlink_to(victim)
        path = str(link_dir / "rc.txt")

    result = await runtime.run_workflow(
        _append_workflow(), {"file": {"path": path}, "text": "INJECTED"}
    )

    assert result["ok"] is False
    assert victim.read_text() == "orig"
    assert "escapes the run directory" in json.dumps(result["errors"])


@pytest.mark.unit
async def test_run_workflow_rejects_node_id_escaping_run_dir(
    runtime: EngineRuntime, tmp_path: Path
):
    escape = tmp_path / "escape"
    node_id = "../" * 12 + str(escape / "newdir" / "pwned").lstrip("/")

    result = await runtime.run_workflow(
        _append_workflow(node_id), {"file": {"path": "x.txt"}, "text": "hi"}
    )

    assert result["ok"] is False
    assert not escape.exists()


@pytest.mark.unit
async def test_recording_context_keeps_relative_paths(tmp_path: Path):
    context = RecordingContext(base_dir=str(tmp_path))
    files_dir = Path(context.files_dir).resolve()
    assert Path(context.get_file_path("a/b.txt")) == files_dir / "a" / "b.txt"
    nested = Path(context.get_node_output_path("each/input"))
    assert nested == Path(context.output_dir).resolve() / "each" / "input.json"


@pytest.mark.unit
def test_default_run_dir_is_per_user():
    import getpass

    assert DEFAULT_RUN_DIR.name == f"wengine-mcp-{getpass.getuser()}"


@pytest.mark.unit
async def test_run_nested_workflow_records_nested_nodes(runtime: EngineRuntime):
    inner = {
        "input_node": {
            "id": "input",
            "type": "Input",
            "params": {"fields": {"text": {"type": "string"}}},
        },
        "output_node": {
            "id": "output",
            "type": "Output",
            "params": {"fields": {"out": {"type": "string"}}},
        },
        "inner_nodes": [
            {"id": "c", "type": "ConstantString", "params": {"value": "x"}}
        ],
        "edges": [
            {
                "source_id": "c",
                "source_key": "value",
                "target_id": "output",
                "target_key": "out",
            }
        ],
    }
    outer = {
        "input_node": {
            "id": "input",
            "type": "Input",
            "params": {
                "fields": {"items": {"type": "array", "items": {"type": "string"}}}
            },
        },
        "output_node": {
            "id": "output",
            "type": "Output",
            "params": {
                "fields": {
                    "sequence": {
                        "type": "array",
                        "items": {"type": "string"},
                    }
                }
            },
        },
        "inner_nodes": [
            {"id": "each", "type": "ForEach", "params": {"workflow": inner}}
        ],
        "edges": [
            {
                "source_id": "input",
                "source_key": "items",
                "target_id": "each",
                "target_key": "sequence",
            },
            {
                "source_id": "each",
                "source_key": "sequence",
                "target_id": "output",
                "target_key": "sequence",
            },
        ],
    }

    result = await runtime.run_workflow(outer, {"items": ["a", "b"]})
    assert result["ok"] is True
    assert result["output"] == {"sequence": ["x", "x"]}
    nested = [node for node in result["nodes"] if node["id"].startswith("each/")]
    assert nested
    assert all(node["status"] == "ok" for node in nested)
    assert list(Path(result["run_dir"]).glob("output/**/*.json"))


@pytest.mark.unit
async def test_engine_yaml_source(tmp_path: Path):
    engine_yaml = tmp_path / "engine.yaml"
    engine_yaml.write_text(
        "schema_version: 1\n"
        "nodes:\n"
        "  Input: aceteam-workflow-engine:Input\n"
        "  Output: aceteam-workflow-engine:Output\n"
        "  Sum: aceteam-workflow-engine:Sum\n"
    )
    runtime = await EngineRuntime.create(
        engine_yaml=engine_yaml,
        run_dir=tmp_path / "runs",
    )
    info = runtime.engine_info()
    assert info["source"] == "engine.yaml"
    assert info["path"] == str(engine_yaml.resolve())
    assert info["node_count"] == 3


@pytest.mark.integration
async def test_stdio_server_round_trip(tmp_path: Path):
    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "workflow_engine.mcp",
            "--run-dir",
            str(tmp_path / "runs"),
        ],
        cwd=str(REPO_ROOT),
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            names = {tool.name for tool in tools.tools}
            assert {
                "list_node_types",
                "describe_node",
                "validate_workflow",
                "run_workflow",
            } <= names

            result = await session.call_tool(
                "list_node_types",
                {"query": "add"},
            )
            listed = json.loads(_text(result))
            assert listed["ok"] is True
            assert listed["count"] == 1
            assert listed["nodes"][0]["type"] == "Add"

            result = await session.call_tool(
                "describe_node",
                {"node_type": "Add", "params": {"num_arguments": 3}},
            )
            described = json.loads(_text(result))
            assert described["ok"] is True
            assert set(described["input_schema"]["properties"]) == {"a", "b", "c"}

            result = await session.call_tool(
                "validate_workflow",
                {"workflow": ADDITION},
            )
            validated = json.loads(_text(result))
            assert validated["ok"] is True
            assert set(validated["input_schema"]["properties"]) == {"c"}

            result = await session.call_tool(
                "run_workflow",
                {"workflow": ADDITION, "input": {"c": -256}},
            )
            data = json.loads(_text(result))
            assert data["ok"] is True
            assert data["output"] == {"sum": 1811}
