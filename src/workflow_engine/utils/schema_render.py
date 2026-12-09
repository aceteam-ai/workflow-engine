"""Compact JSON-schema renderers for node and workflow I/O.

The full Pydantic schemas carry ``$defs``/``$ref`` noise that is useful for
debugging but expensive to hand to a model or a terminal. These helpers render
the same types in the engine's compact ``x-value-type`` form, which is also the
shape workflow JSON uses. Shared by the CLI and the MCP server so both describe
types identically.
"""

from typing import Any

from ..core.values.data import Data, DataValue
from ..core.values.mapping import StringMapValue
from ..core.values.sequence import SequenceValue
from ..core.values.value import Value, get_origin_and_args


def compact_value_schema(value_cls: type[Value]) -> dict[str, Any]:
    """Render a Value subclass as a compact `x-value-type`-shaped schema.

    Concrete types serialize as `{"x-value-type": "<Name>"}`. Generic
    composites unfold into the standard JSON Schema shape (`type: array`,
    `type: object` with `additionalProperties`, or full Data layout) with
    `x-value-type` on the inner Value(s). A fully-open item type (the bare
    `Value` class, as in `SequenceValue[Value]`/`StringMapValue[Value]`) has
    no `x-value-type` to resolve, so it renders as `items: true` /
    `additionalProperties: true`, matching `SequenceValueSchema` /
    `StringMapValueSchema`.
    """
    origin, args = get_origin_and_args(value_cls)
    if not args:
        return {"x-value-type": origin.__name__}
    if issubclass(origin, SequenceValue):
        item_type = args[0]
        items = True if item_type is Value else compact_value_schema(item_type)
        return {"type": "array", "items": items}
    if issubclass(origin, StringMapValue):
        item_type = args[0]
        additional_properties = (
            True if item_type is Value else compact_value_schema(item_type)
        )
        return {
            "type": "object",
            "additionalProperties": additional_properties,
        }
    if issubclass(origin, DataValue):
        inner = args[0]
        if isinstance(inner, type) and issubclass(inner, Data):
            return compact_data_schema(inner)
    # Unknown generic — fall back to the registered name.
    return {"x-value-type": value_cls.__name__}


def compact_data_schema(data_cls: type[Data]) -> dict[str, Any]:
    """Render a Data subclass as a compact object schema."""
    properties: dict[str, Any] = {}
    required: list[str] = []
    for name, info in data_cls.model_fields.items():
        ann = info.annotation
        if isinstance(ann, type) and issubclass(ann, Value):
            prop = compact_value_schema(ann)
        else:
            prop = {"description": f"<unrepresentable annotation: {ann!r}>"}
        if info.title:
            prop["title"] = info.title
        if info.description:
            prop["description"] = info.description
        properties[name] = prop
        if info.is_required():
            required.append(name)
    out: dict[str, Any] = {
        "type": "object",
        "title": data_cls.__name__,
        "properties": properties,
    }
    if required:
        out["required"] = required
    return out


__all__ = ["compact_data_schema", "compact_value_schema"]
