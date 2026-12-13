"""Unit tests for the JSON parse/get nodes and JSON->value casts."""

from decimal import Decimal

import pytest

from workflow_engine import (
    Edge,
    ErrorClass,
    FloatValue,
    JSONValue,
    NullValue,
    StakeholderLevel,
    StringValue,
    Workflow,
    WorkflowEngine,
    WorkflowExecutionResultStatus,
)
from workflow_engine.contexts import InMemoryExecutionContext
from workflow_engine.nodes import JSONGetNode, ParseJSONNode


@pytest.fixture
def engine() -> WorkflowEngine:
    return WorkflowEngine()


@pytest.fixture
def context() -> InMemoryExecutionContext:
    return InMemoryExecutionContext()


def single_error(result):
    errors = result.errors.node_errors["node"]
    assert len(errors) == 1
    error = errors[0]
    assert error is not None
    return error


@pytest.mark.unit
@pytest.mark.asyncio
async def test_parse_json_object(
    engine: WorkflowEngine, context: InMemoryExecutionContext
):
    result = await engine.execute_node(
        context=context,
        node=ParseJSONNode,
        input={"text": '{"name": "Ada", "amount": 12}'},
    )
    assert result.status is WorkflowExecutionResultStatus.SUCCESS
    value = result.output["value"]
    assert isinstance(value, JSONValue)
    assert value.root == {"name": "Ada", "amount": 12}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_parse_json_array(
    engine: WorkflowEngine, context: InMemoryExecutionContext
):
    result = await engine.execute_node(
        context=context,
        node=ParseJSONNode,
        input={"text": "[1, 2, 3]"},
    )
    assert result.status is WorkflowExecutionResultStatus.SUCCESS
    assert result.output["value"].root == [1, 2, 3]


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("true", True),
        ("false", False),
        ("null", None),
        ('"text"', "text"),
        ("12", 12),
    ],
)
async def test_parse_json_scalars(
    engine: WorkflowEngine,
    context: InMemoryExecutionContext,
    text: str,
    expected: object,
):
    result = await engine.execute_node(
        context=context,
        node=ParseJSONNode,
        input={"text": text},
    )
    assert result.status is WorkflowExecutionResultStatus.SUCCESS
    assert result.output["value"].root == expected


@pytest.mark.unit
@pytest.mark.asyncio
async def test_parse_json_preserves_decimal_precision(
    engine: WorkflowEngine, context: InMemoryExecutionContext
):
    # A plain float parser would round this to 0.12345678901234568 before
    # JSONValue stored it. The parsed value must keep every digit.
    result = await engine.execute_node(
        context=context,
        node=ParseJSONNode,
        input={"text": '{"price": 0.1234567890123456789012345678901234}'},
    )
    assert result.status is WorkflowExecutionResultStatus.SUCCESS
    price = result.output["value"].root["price"]
    assert isinstance(price, Decimal)
    assert price == Decimal("0.1234567890123456789012345678901234")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_parse_json_large_exponent(
    engine: WorkflowEngine, context: InMemoryExecutionContext
):
    # 1e400 is valid JSON but overflows a Python float to inf, which JSONValue
    # rejects. Parsing with Decimal keeps it finite and exact.
    result = await engine.execute_node(
        context=context,
        node=ParseJSONNode,
        input={"text": '{"n": 1e400}'},
    )
    assert result.status is WorkflowExecutionResultStatus.SUCCESS
    assert result.output["value"].root["n"] == Decimal("1E+400")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_parse_json_rejects_invalid_text(
    engine: WorkflowEngine, context: InMemoryExecutionContext
):
    result = await engine.execute_node(
        context=context,
        node=ParseJSONNode,
        input={"text": "not json"},
    )
    assert result.status is WorkflowExecutionResultStatus.ERROR
    error = single_error(result)
    assert error.level is StakeholderLevel.USER
    assert error.error_class is ErrorClass.VALIDATION
    assert error.message == "Invalid JSON: Expecting value (line 1, column 1)"


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["NaN", "Infinity", "-Infinity", '{"n": NaN}'])
async def test_parse_json_rejects_nonstandard_constants(
    engine: WorkflowEngine,
    context: InMemoryExecutionContext,
    text: str,
):
    result = await engine.execute_node(
        context=context,
        node=ParseJSONNode,
        input={"text": text},
    )
    assert result.status is WorkflowExecutionResultStatus.ERROR
    error = single_error(result)
    assert error.level is StakeholderLevel.USER
    assert error.error_class is ErrorClass.VALIDATION
    assert "not valid JSON" in error.message


@pytest.mark.unit
@pytest.mark.asyncio
async def test_json_get(engine: WorkflowEngine, context: InMemoryExecutionContext):
    result = await engine.execute_node(
        context=context,
        node=JSONGetNode,
        input={"value": JSONValue({"name": "Ada", "amount": 12})},
        params={"key": "name"},
    )
    assert result.status is WorkflowExecutionResultStatus.SUCCESS
    assert result.output["value"].root == "Ada"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_json_get_null(engine: WorkflowEngine, context: InMemoryExecutionContext):
    result = await engine.execute_node(
        context=context,
        node=JSONGetNode,
        input={"value": JSONValue({"name": None})},
        params={"key": "name"},
    )
    assert result.status is WorkflowExecutionResultStatus.SUCCESS
    value = result.output["value"]
    assert value.root is None
    assert (await value.cast_to(NullValue, context=context)).root is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_json_get_nested_object(
    engine: WorkflowEngine, context: InMemoryExecutionContext
):
    outer = await engine.execute_node(
        context=context,
        node=JSONGetNode,
        input={"value": JSONValue({"user": {"name": "Ada"}})},
        params={"key": "user"},
    )
    assert outer.status is WorkflowExecutionResultStatus.SUCCESS

    inner = await engine.execute_node(
        context=context,
        node=JSONGetNode,
        input={"value": outer.output["value"]},
        params={"key": "name"},
    )
    assert inner.status is WorkflowExecutionResultStatus.SUCCESS
    assert inner.output["value"].root == "Ada"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_json_get_missing_key(
    engine: WorkflowEngine, context: InMemoryExecutionContext
):
    result = await engine.execute_node(
        context=context,
        node=JSONGetNode,
        input={"value": JSONValue({"name": "Ada"})},
        params={"key": "nope"},
    )
    assert result.status is WorkflowExecutionResultStatus.ERROR
    error = single_error(result)
    assert error.level is StakeholderLevel.USER
    assert error.error_class is ErrorClass.VALIDATION
    assert error.message == ("JSON object has no key 'nope'; available keys: ['name']")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_json_get_rejects_non_object(
    engine: WorkflowEngine, context: InMemoryExecutionContext
):
    result = await engine.execute_node(
        context=context,
        node=JSONGetNode,
        input={"value": JSONValue([1, 2, 3])},
        params={"key": "name"},
    )
    assert result.status is WorkflowExecutionResultStatus.ERROR
    error = single_error(result)
    assert error.level is StakeholderLevel.USER
    assert error.error_class is ErrorClass.VALIDATION
    assert error.message == (
        "Cannot read key 'name' from a JSON array; expected a JSON object."
    )


@pytest.mark.unit
def test_nodes_resolve_by_registry_name(engine: WorkflowEngine):
    parse = engine.create_node("ParseJSON", id="parse")
    get = engine.create_node("JSONGet", id="get", params={"key": "name"})
    assert isinstance(parse, ParseJSONNode)
    assert isinstance(get, JSONGetNode)


@pytest.mark.unit
def test_json_string_casts_to_string():
    assert JSONValue.can_cast_to(StringValue)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_json_string_cast(context: InMemoryExecutionContext):
    value = await JSONValue("Ada").cast_to(StringValue, context=context)
    assert value.root == "Ada"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_parse_and_get_workflow(
    engine: WorkflowEngine, context: InMemoryExecutionContext
):
    input_node = engine.create_input_node(text=StringValue)
    output_node = engine.create_output_node(name=StringValue, amount=FloatValue)
    parse = engine.create_node(ParseJSONNode, id="parse")
    get_name = engine.create_node(JSONGetNode, id="get_name", params={"key": "name"})
    get_amount = engine.create_node(
        JSONGetNode, id="get_amount", params={"key": "amount"}
    )
    workflow = Workflow(
        input_node=input_node,
        output_node=output_node,
        inner_nodes=[parse, get_name, get_amount],
        edges=[
            Edge.from_nodes(
                source=input_node, source_key="text", target=parse, target_key="text"
            ),
            Edge.from_nodes(
                source=parse, source_key="value", target=get_name, target_key="value"
            ),
            Edge.from_nodes(
                source=parse, source_key="value", target=get_amount, target_key="value"
            ),
            Edge.from_nodes(
                source=get_name,
                source_key="value",
                target=output_node,
                target_key="name",
            ),
            Edge.from_nodes(
                source=get_amount,
                source_key="value",
                target=output_node,
                target_key="amount",
            ),
        ],
    )
    result = await engine.execute(
        context=context,
        workflow=workflow,
        input={"text": '{"name": "Ada", "amount": 12}'},
    )
    assert result.status is WorkflowExecutionResultStatus.SUCCESS
    assert result.output["name"] == "Ada"
    assert result.output["amount"] == 12
