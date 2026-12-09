"""Engine runtime and per-node recording for the MCP server.

The MCP tools are thin wrappers over this module: it owns engine discovery
(`engine.yaml` or built-in nodes), workflow validation, and execution with a
:class:`RecordingContext` that captures per-node status and output.
"""

from __future__ import annotations

import getpass
import os
import tempfile
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Self

from overrides import override

from workflow_engine.cli.engine_init import initial_nodes_config
from workflow_engine.cli.uv_project import find_engine_yaml
from workflow_engine.contexts.local import LocalContext
from workflow_engine.core.config import WorkflowEngineConfig
from workflow_engine.core.context import ValidationContext
from workflow_engine.core.engine import WorkflowEngine
from workflow_engine.core.error import (
    ErrorClass,
    ShouldYield,
    WorkflowErrors,
    WorkflowException,
)
from workflow_engine.core.execution import WorkflowExecutionResultStatus
from workflow_engine.core.node import Node
from workflow_engine.core.values import DataMapping, dump_data_mapping
from workflow_engine.core.values.data import Data
from workflow_engine.core.workflow import Workflow
from workflow_engine.utils.schema_render import compact_data_schema


def _default_run_dir() -> Path:
    """A per-user run directory, so users on a shared host do not collide."""
    try:
        user = getpass.getuser()
    except Exception:
        user = "user"
    return Path(tempfile.gettempdir()) / f"wengine-mcp-{user}"


DEFAULT_RUN_DIR = _default_run_dir()


def _confine(root: str, path: str, *, what: str) -> str:
    """Resolve `path` and refuse it unless it stays inside `root`.

    MCP clients are models, so workflow file paths and node ids are untrusted.
    Absolute paths, `..` segments and symlinks out of the run directory are
    all rejected.
    """
    real_root = os.path.realpath(root)
    real_path = os.path.realpath(path)
    if os.path.commonpath([real_root, real_path]) != real_root:
        raise WorkflowException.for_user(
            f"{what} escapes the run directory",
            error_class=ErrorClass.PERMISSION,
        )
    return real_path


@dataclass
class _NodeRun:
    """What happened to one node invocation."""

    id: str
    type: str
    status: str = "running"
    attempts: int = 0
    started_at: float = field(default_factory=time.perf_counter)
    duration_ms: float | None = None
    output: dict[str, Any] | None = None
    error: str | None = None
    message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "type": self.type,
            "status": self.status,
            "attempts": self.attempts,
        }
        if self.duration_ms is not None:
            data["duration_ms"] = round(self.duration_ms, 3)
        if self.output is not None:
            data["output"] = self.output
        if self.error is not None:
            data["error"] = self.error
        if self.message is not None:
            data["message"] = self.message
        return data


class RecordingContext(LocalContext):
    """A LocalContext that records per-node status, timing and output.

    LocalContext already persists node artifacts; this adds the in-memory
    view that the MCP server returns to the client.
    """

    def __init__(self, *, base_dir: str) -> None:
        super().__init__(base_dir=base_dir)
        self._nodes: dict[str, _NodeRun] = {}

    @override
    def get_file_path(self, path: str) -> str:
        return _confine(
            self.files_dir,
            super().get_file_path(path),
            what=f"File path {path!r}",
        )

    @override
    def get_node_input_path(self, node_id: str) -> str:
        return _confine(
            self.input_dir,
            super().get_node_input_path(node_id),
            what=f"Node id {node_id!r}",
        )

    @override
    def get_node_output_path(self, node_id: str) -> str:
        return _confine(
            self.output_dir,
            super().get_node_output_path(node_id),
            what=f"Node id {node_id!r}",
        )

    @override
    def node_error_path(self, node_id: str) -> str:
        return _confine(
            self.run_dir,
            super().node_error_path(node_id),
            what=f"Node id {node_id!r}",
        )

    def _record(self, node: Node) -> _NodeRun:
        record = self._nodes.get(node.id)
        if record is None:
            record = _NodeRun(id=node.id, type=node.type)
            self._nodes[node.id] = record
        return record

    def node_statuses(self, workflow_nodes: Iterable[Node]) -> list[dict[str, Any]]:
        """Every node that ran, plus top-level nodes that never started."""
        records = sorted(self._nodes.values(), key=lambda record: record.started_at)
        seen = set(self._nodes)
        for node in workflow_nodes:
            if node.id not in seen:
                records.append(
                    _NodeRun(
                        id=node.id,
                        type=node.type,
                        status="not_run",
                        started_at=float("inf"),
                    )
                )
        return [record.to_dict() for record in records]

    @override
    async def on_node_start(
        self,
        *,
        node: Node,
        input_type: type[Data],
        output_type: type[Data],
        input: DataMapping,
    ) -> DataMapping | None:
        cached = await super().on_node_start(
            node=node,
            input_type=input_type,
            output_type=output_type,
            input=input,
        )
        record = self._record(node)
        record.status = "running"
        record.attempts += 1
        record.started_at = time.perf_counter()
        record.duration_ms = None
        record.output = None
        record.error = None
        record.message = None
        return cached

    @override
    async def on_node_finish(
        self,
        *,
        node: Node,
        input_type: type[Data],
        output_type: type[Data],
        input: DataMapping,
        output: DataMapping,
    ) -> DataMapping:
        result = await super().on_node_finish(
            node=node,
            input_type=input_type,
            output_type=output_type,
            input=input,
            output=output,
        )
        record = self._record(node)
        record.status = "ok"
        record.duration_ms = (time.perf_counter() - record.started_at) * 1000
        record.output = dict(dump_data_mapping(output))
        return result

    @override
    async def on_node_yield(
        self,
        *,
        node: Node,
        input_type: type[Data],
        output_type: type[Data],
        input: DataMapping,
        exception: ShouldYield,
    ) -> None:
        await super().on_node_yield(
            node=node,
            input_type=input_type,
            output_type=output_type,
            input=input,
            exception=exception,
        )
        record = self._record(node)
        record.status = "yielded"
        record.duration_ms = (time.perf_counter() - record.started_at) * 1000
        record.message = exception.message

    @override
    async def on_node_error(
        self,
        *,
        node: Node,
        input_type: type[Data],
        output_type: type[Data],
        input: DataMapping,
        exception: WorkflowException,
    ) -> WorkflowException | DataMapping:
        result = await super().on_node_error(
            node=node,
            input_type=input_type,
            output_type=output_type,
            input=input,
            exception=exception,
        )
        record = self._record(node)
        record.duration_ms = (time.perf_counter() - record.started_at) * 1000
        if isinstance(result, Mapping):
            record.status = "ok"
            record.output = dict(dump_data_mapping(result))
        else:
            record.status = "error"
            record.error = result.message
        return result


def _error(exc: Exception) -> dict[str, Any]:
    return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _dump_errors(errors: WorkflowErrors) -> dict[str, Any]:
    """Serialize workflow errors without stack traces.

    The per-node status already names what failed and why; tracebacks are long,
    model-hostile, and remain available in the run directory artifacts.
    """
    data = errors.model_dump(mode="json")
    for error in data.get("workflow_errors") or []:
        if isinstance(error, dict):
            error.pop("traceback", None)
    for node_errors in (data.get("node_errors") or {}).values():
        for error in node_errors or []:
            if isinstance(error, dict):
                error.pop("traceback", None)
    return data


class EngineRuntime:
    """A ready-to-use engine plus its source and run directory."""

    def __init__(
        self,
        *,
        engine: WorkflowEngine,
        source: Literal["builtin", "engine.yaml"],
        engine_yaml: Path | None,
        run_dir: Path,
    ):
        self.engine = engine
        self.source = source
        self.engine_yaml = engine_yaml
        self.run_dir = run_dir

    @classmethod
    async def create(
        cls,
        *,
        engine_yaml: str | Path | None = None,
        run_dir: str | Path | None = None,
    ) -> Self:
        path = Path(engine_yaml) if engine_yaml is not None else None
        if path is None:
            path = find_engine_yaml(Path.cwd())
        source: Literal["builtin", "engine.yaml"]
        if path is not None:
            path = path.expanduser().resolve()
            config = WorkflowEngineConfig.load(path)
            source = "engine.yaml"
        else:
            config = WorkflowEngineConfig.model_validate(
                {"schema_version": 1, "nodes": initial_nodes_config()}
            )
            source = "builtin"

        target = Path(run_dir) if run_dir is not None else DEFAULT_RUN_DIR
        target = target.expanduser().resolve()
        target.mkdir(mode=0o700, parents=True, exist_ok=True)
        engine = await WorkflowEngine.from_config(config)
        return cls(
            engine=engine,
            source=source,
            engine_yaml=path,
            run_dir=target,
        )

    def engine_info(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "path": str(self.engine_yaml) if self.engine_yaml else None,
            "node_count": sum(1 for _ in self.engine.node_registry.items()),
            "run_dir": str(self.run_dir),
        }

    async def list_nodes(self, query: str = "") -> dict[str, Any]:
        needle = query.strip().lower()
        nodes: list[dict[str, Any]] = []
        for name, cls in self.engine.node_registry.items():
            info = getattr(cls, "TYPE_INFO", None)
            display = getattr(info, "display_name", name) if info else name
            description = (getattr(info, "description", None) if info else None) or ""
            if needle and needle not in f"{name} {display} {description}".lower():
                continue
            nodes.append(
                {
                    "type": name,
                    "display_name": display,
                    "description": description,
                    "version": getattr(info, "version", None) if info else None,
                }
            )
        nodes.sort(key=lambda node: node["type"].lower())
        return {
            "ok": True,
            "engine": self.engine_info(),
            "count": len(nodes),
            "nodes": nodes,
        }

    async def describe_node(
        self,
        node_type: str,
        params: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            node = self.engine.create_node(
                node_type,
                id="inspect",
                params=dict(params or {}),
            )
            context = ValidationContext(
                node_registry=self.engine.node_registry,
                value_registry=self.engine.value_registry,
            )
            input_type = await node.input_type(context)
            output_type = await node.output_type(context)
        except Exception as exc:
            return _error(exc)

        info = getattr(node, "TYPE_INFO", None)
        parameter_schema = getattr(info, "parameter_schema", None) if info else None
        if parameter_schema is not None:
            parameter_schema = parameter_schema.model_dump(mode="json")
        return {
            "ok": True,
            "type": node_type,
            "display_name": getattr(info, "display_name", node_type)
            if info
            else node_type,
            "description": (getattr(info, "description", None) if info else None) or "",
            "version": getattr(info, "version", None) if info else None,
            "parameter_schema": parameter_schema,
            "input_schema": compact_data_schema(input_type),
            "output_schema": compact_data_schema(output_type),
        }

    async def validate_workflow(
        self,
        workflow: Mapping[str, Any],
    ) -> dict[str, Any]:
        try:
            wf = Workflow.model_validate(workflow)
            validated = await self.engine.validate(wf)
        except Exception as exc:
            return _error(exc)
        return {
            "ok": True,
            "input_schema": compact_data_schema(validated.input_type),
            "output_schema": compact_data_schema(validated.output_type),
        }

    async def run_workflow(
        self,
        workflow: Mapping[str, Any],
        input_data: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            wf = Workflow.model_validate(workflow)
            context = RecordingContext(base_dir=str(self.run_dir))
            started = time.perf_counter()
            result = await self.engine.execute(
                context=context,
                workflow=wf,
                input=dict(input_data or {}),
            )
            duration_ms = (time.perf_counter() - started) * 1000
        except Exception as exc:
            return _error(exc)

        status = result.status
        return {
            "ok": status is WorkflowExecutionResultStatus.SUCCESS,
            "status": status.value,
            "output": dict(dump_data_mapping(result.output)),
            "errors": _dump_errors(result.errors),
            "node_yields": dict(result.node_yields),
            "nodes": context.node_statuses(wf.nodes),
            "run_dir": context.run_dir,
            "duration_ms": round(duration_ms, 3),
        }


__all__ = ["DEFAULT_RUN_DIR", "EngineRuntime", "RecordingContext"]
