from typing import ClassVar, cast

import pytest
from overrides import override
from pydantic import ConfigDict, Field, ValidationError
from pydantic.fields import FieldInfo

from workflow_engine import (
    BooleanValue,
    Data,
    DataValue,
    Edge,
    Empty,
    ExecutionContext,
    FieldSchemaMappingValue,
    FloatValue,
    IntegerValue,
    JSONValue,
    Node,
    NodeTypeInfo,
    SequenceValue,
    Workflow,
    WorkflowEngine,
    WorkflowExecutionResultStatus,
)
from workflow_engine.contexts import InMemoryExecutionContext
from workflow_engine.core.stakeholder import StakeholderLevel
from workflow_engine.nodes import AddNode, DivideNode, ForEachNode, SubtractNode

factory_calls = 0


def make_optional_value(validated_data: dict[str, JSONValue]) -> JSONValue:
    global factory_calls
    factory_calls += 1
    return JSONValue({"key": validated_data["required"].root, "call": factory_calls})


class DefaultsInput(Data):
    required: JSONValue
    literal: JSONValue = Field(default=JSONValue("literal"))
    generated: JSONValue = Field(default_factory=make_optional_value)


class DefaultsOutput(Data):
    result: JSONValue


class DefaultsNode(Node[DefaultsInput, DefaultsOutput, Empty]):
    TYPE_INFO: ClassVar[NodeTypeInfo] = NodeTypeInfo.from_parameter_type(
        display_name="Defaults",
        description="Exercise inferred input defaults.",
        version="1.0.0",
        parameter_type=Empty,
    )

    @classmethod
    def static_input_type(cls) -> type[DefaultsInput]:
        return DefaultsInput

    @classmethod
    def static_output_type(cls) -> type[DefaultsOutput]:
        return DefaultsOutput

    async def run(self, *, context, input_type, output_type, input):
        return output_type(result=JSONValue(input.model_dump(mode="json")))


class ValidatedDefaultInput(Data):
    model_config = ConfigDict(validate_default=True)
    optional: JSONValue = Field(default_factory=lambda: cast(JSONValue, None))


class ValidatedDefaultNode(Node[ValidatedDefaultInput, DefaultsOutput, Empty]):
    TYPE_INFO: ClassVar[NodeTypeInfo] = NodeTypeInfo.from_parameter_type(
        display_name="Validated Default",
        description="Exercise source Data model configuration.",
        version="1.0.0",
        parameter_type=Empty,
    )

    @classmethod
    def static_input_type(cls) -> type[ValidatedDefaultInput]:
        return ValidatedDefaultInput

    @classmethod
    def static_output_type(cls) -> type[DefaultsOutput]:
        return DefaultsOutput

    async def run(self, *, context, input_type, output_type, input):
        return output_type(result=input.optional)


@pytest.fixture
def engine() -> WorkflowEngine:
    return WorkflowEngine()


@pytest.fixture
def context() -> InMemoryExecutionContext:
    return InMemoryExecutionContext()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_execute_node_infers_fields(
    engine: WorkflowEngine,
    context: InMemoryExecutionContext,
):
    result = await engine.execute_node(
        context=context,
        node=SubtractNode,
        input={"minuend": 10, "subtrahend": 3},
    )

    assert result.status is WorkflowExecutionResultStatus.SUCCESS
    assert result.output == {"difference": 7}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_execute_node_resolves_dynamic_input_fields(
    engine: WorkflowEngine,
    context: InMemoryExecutionContext,
):
    result = await engine.execute_node(
        context=context,
        node=AddNode,
        params={"num_arguments": 3},
        input={"a": 1, "b": 2, "c": 3},
    )

    assert result.status is WorkflowExecutionResultStatus.SUCCESS
    assert result.output == {"sum": 6}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_execute_node_surfaces_node_errors(
    engine: WorkflowEngine,
    context: InMemoryExecutionContext,
):
    result = await engine.execute_node(
        context=context,
        node=DivideNode,
        input={"dividend": 1, "divisor": 0},
    )

    assert result.status is WorkflowExecutionResultStatus.ERROR
    assert "node" in result.errors.node_errors
    messages = result.errors.messages()
    assert any("divide by zero" in message.lower() for message in messages)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_build_single_node_workflow_accepts_explicit_fields(
    engine: WorkflowEngine,
    context: InMemoryExecutionContext,
):
    workflow = await engine.build_single_node_workflow(
        SubtractNode,
        input_fields={"minuend": FloatValue, "subtrahend": FloatValue},
        output_fields={"difference": FloatValue},
    )
    result = await engine.execute(
        context=context,
        workflow=workflow,
        input={"minuend": 5, "subtrahend": 2},
    )

    assert result.status is WorkflowExecutionResultStatus.SUCCESS
    assert result.output == {"difference": 3}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_execute_node_respects_user_visible_error_level(
    engine: WorkflowEngine,
    context: InMemoryExecutionContext,
):
    result = await engine.execute_node(
        context=context,
        node=DivideNode,
        input={"dividend": 1, "divisor": 0},
    )

    error = result.errors.node_errors["node"][0]
    assert error is not None
    assert error.level is StakeholderLevel.USER


class _OptionalPortsInput(Data):
    keys: IntegerValue = Field(title="Keys", description="A required input.")
    offset: IntegerValue = Field(
        default=IntegerValue(3), title="Offset", description="Has a default."
    )
    extra: JSONValue = Field(
        default_factory=lambda: JSONValue(None),
        title="Extra",
        description="Has a default factory.",
    )


class _OptionalPortsOutput(Data):
    total: IntegerValue = Field(title="Total", description="keys plus offset.")
    extra_was_null: BooleanValue = Field(
        title="Extra was null", description="Whether extra was left as null."
    )


class _OptionalPortsNode(Node[_OptionalPortsInput, _OptionalPortsOutput, Empty]):
    TYPE_INFO: ClassVar[NodeTypeInfo] = NodeTypeInfo.from_parameter_type(
        display_name="Optional Ports Probe", version="1.0.0", parameter_type=Empty
    )

    @classmethod
    @override
    def static_input_type(cls) -> type[_OptionalPortsInput]:
        return _OptionalPortsInput

    @classmethod
    @override
    def static_output_type(cls) -> type[_OptionalPortsOutput]:
        return _OptionalPortsOutput

    @override
    async def run(
        self,
        *,
        context: ExecutionContext,
        input_type: type[_OptionalPortsInput],
        output_type: type[_OptionalPortsOutput],
        input: _OptionalPortsInput,
    ) -> _OptionalPortsOutput:
        return output_type(
            total=IntegerValue(input.keys.root + input.offset.root),
            extra_was_null=BooleanValue(input.extra.root is None),
        )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_execute_node_applies_defaults_for_omitted_optional_ports(
    engine: WorkflowEngine,
    context: InMemoryExecutionContext,
):
    result = await engine.execute_node(
        context=context,
        node=_OptionalPortsNode,
        input={"keys": 4},
    )

    assert result.status is WorkflowExecutionResultStatus.SUCCESS, (
        result.errors.messages()
    )
    assert result.output == {"total": 7, "extra_was_null": True}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_execute_node_supplied_optional_ports_override_defaults(
    engine: WorkflowEngine,
    context: InMemoryExecutionContext,
):
    result = await engine.execute_node(
        context=context,
        node=_OptionalPortsNode,
        input={"keys": 4, "offset": 10, "extra": {"year": 2020}},
    )

    assert result.status is WorkflowExecutionResultStatus.SUCCESS, (
        result.errors.messages()
    )
    assert result.output == {"total": 14, "extra_was_null": False}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_execute_node_still_rejects_omitted_required_port(
    engine: WorkflowEngine,
    context: InMemoryExecutionContext,
):
    with pytest.raises(ValidationError, match="keys"):
        await engine.execute_node(
            context=context,
            node=_OptionalPortsNode,
            input={"offset": 1},
        )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_single_node_workflow_input_schema_marks_only_required_ports(
    engine: WorkflowEngine,
):
    workflow = await engine.build_single_node_workflow(_OptionalPortsNode)
    validated = await engine.validate(workflow)

    fields = validated.input_type.model_fields
    assert fields["keys"].is_required()
    assert not fields["offset"].is_required()
    assert not fields["extra"].is_required()

    schema = workflow.input_node.params.fields.to_data_schema("InputData")
    assert list(schema.required) == ["keys"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_single_node_workflow_defaults_survive_serialization_roundtrip(
    engine: WorkflowEngine,
    context: InMemoryExecutionContext,
):
    workflow = await engine.build_single_node_workflow(_OptionalPortsNode)
    restored = Workflow.model_validate(workflow.model_dump(mode="json"))

    result = await engine.execute(context=context, workflow=restored, input={"keys": 1})

    assert result.status is WorkflowExecutionResultStatus.SUCCESS, (
        result.errors.messages()
    )
    assert result.output == {"total": 4, "extra_was_null": True}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_default_factory_port_survives_nested_foreach(
    engine: WorkflowEngine,
    context: InMemoryExecutionContext,
):
    inner = await engine.validate(
        await engine.build_single_node_workflow(_OptionalPortsNode)
    )
    input_element = DataValue[inner.input_type]
    output_element = DataValue[inner.output_type]
    outer = Workflow(
        input_node=(
            input_node := engine.create_input_node(
                sequence=SequenceValue[input_element]
            )
        ),
        output_node=(
            output_node := engine.create_output_node(
                results=SequenceValue[output_element]
            )
        ),
        inner_nodes=[
            for_each := engine.create_node(
                ForEachNode, id="for_each", params={"workflow": inner}
            )
        ],
        edges=[
            Edge.from_nodes(
                source=input_node,
                target=for_each,
                source_key="sequence",
                target_key="sequence",
            ),
            Edge.from_nodes(
                source=for_each,
                target=output_node,
                source_key="sequence",
                target_key="results",
            ),
        ],
    )
    restored = Workflow.model_validate(outer.model_dump(mode="json"))

    result = await engine.execute(
        context=context, workflow=restored, input={"sequence": [{"keys": 4}]}
    )
    assert result.status is WorkflowExecutionResultStatus.SUCCESS, (
        result.errors.messages()
    )
    assert result.output["results"].model_dump(mode="json") == [
        {"total": 7, "extra_was_null": True}
    ]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_build_single_node_workflow_accepts_explicit_optional_fields(
    engine: WorkflowEngine,
    context: InMemoryExecutionContext,
):
    workflow = await engine.build_single_node_workflow(
        _OptionalPortsNode,
        input_fields={
            "keys": IntegerValue,
            "offset": (IntegerValue, FieldInfo(default=IntegerValue(100))),
            "extra": (JSONValue, FieldInfo(default_factory=lambda: JSONValue(None))),
        },
    )
    result = await engine.execute(context=context, workflow=workflow, input={"keys": 1})

    assert result.status is WorkflowExecutionResultStatus.SUCCESS, (
        result.errors.messages()
    )
    assert result.output == {"total": 101, "extra_was_null": True}


@pytest.mark.unit
def test_field_schema_mapping_records_defaults_as_json():
    fields = FieldSchemaMappingValue.from_fields(
        keys=IntegerValue,
        required_pair=(IntegerValue, FieldInfo(description="No default.")),
        offset=(IntegerValue, FieldInfo(default=IntegerValue(3))),
        extra=(JSONValue, FieldInfo(default_factory=lambda: JSONValue({"a": [1]}))),
    )
    schema = fields.to_data_schema("InputData")

    assert list(schema.required) == ["keys", "required_pair"]
    for name in ("keys", "required_pair"):
        assert "default" not in schema.properties[name].model_fields_set
    assert "default" in schema.properties["offset"].model_fields_set
    assert schema.properties["offset"].default == 3
    assert schema.properties["extra"].default == {"a": [1]}


@pytest.mark.unit
def test_field_schema_mapping_keeps_data_dependent_factory_required():
    fields = FieldSchemaMappingValue.from_fields(
        keys=IntegerValue,
        derived=(
            IntegerValue,
            FieldInfo(default_factory=lambda data: IntegerValue(data["keys"].root)),
        ),
    )
    schema = fields.to_data_schema("InputData")

    assert list(schema.required) == ["keys", "derived"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_inferred_defaults_survive_repeated_execution_and_json_reload(
    engine: WorkflowEngine,
):
    global factory_calls
    factory_calls = 0
    workflow = await engine.build_single_node_workflow(DefaultsNode)
    assert factory_calls == 0
    await engine.validate(workflow)
    assert factory_calls == 0
    restored = type(workflow).model_validate_json(workflow.model_dump_json())
    assert factory_calls == 0

    first = await engine.execute(
        context=InMemoryExecutionContext(), workflow=workflow, input={"required": 1}
    )
    second = await engine.execute(
        context=InMemoryExecutionContext(), workflow=restored, input={"required": 2}
    )
    assert first.status is WorkflowExecutionResultStatus.SUCCESS
    assert second.status is WorkflowExecutionResultStatus.SUCCESS
    assert first.output == {
        "result": {
            "required": 1,
            "literal": "literal",
            "generated": {"key": 1, "call": 1},
        }
    }
    assert second.output == {
        "result": {
            "required": 2,
            "literal": "literal",
            "generated": {"key": 2, "call": 2},
        }
    }
    assert factory_calls == 2


@pytest.mark.unit
@pytest.mark.asyncio
async def test_execute_node_default_override_and_explicit_fields(
    engine: WorkflowEngine,
):
    global factory_calls
    factory_calls = 0
    result = await engine.execute_node(
        context=InMemoryExecutionContext(),
        node=DefaultsNode,
        input={"required": 3, "generated": {"supplied": True}},
    )
    assert result.status is WorkflowExecutionResultStatus.SUCCESS
    assert result.output == {
        "result": {
            "required": 3,
            "literal": "literal",
            "generated": {"supplied": True},
        }
    }
    assert factory_calls == 0

    with pytest.raises(ValidationError, match="literal"):
        await engine.execute_node(
            context=InMemoryExecutionContext(),
            node=DefaultsNode,
            input={"required": 3},
            input_fields={
                "required": JSONValue,
                "literal": JSONValue,
                "generated": JSONValue,
            },
        )
    with pytest.raises(ValidationError, match="required"):
        await engine.execute_node(
            context=InMemoryExecutionContext(),
            node=DefaultsNode,
            input={"generated": None},
        )

    subset = await engine.execute_node(
        context=InMemoryExecutionContext(),
        node=DefaultsNode,
        input={"required": 4},
        input_fields={"required": JSONValue},
    )
    assert subset.status is WorkflowExecutionResultStatus.SUCCESS
    assert subset.output == {
        "result": {
            "required": 4,
            "literal": "literal",
            "generated": {"key": 4, "call": 1},
        }
    }


@pytest.mark.unit
@pytest.mark.asyncio
async def test_inferred_defaults_follow_namespaced_source_and_model_config(
    engine: WorkflowEngine,
):
    workflow = await engine.build_single_node_workflow(ValidatedDefaultNode)
    assert workflow.input_node.source_node_id == "node"
    namespaced = workflow.with_namespace("outer")
    assert namespaced.input_node.source_node_id == "outer/node"
    assert namespaced.output_node.source_node_id is None
    restored = type(namespaced).model_validate_json(namespaced.model_dump_json())
    result = await engine.execute(
        context=InMemoryExecutionContext(), workflow=restored, input={}
    )
    assert result.status is WorkflowExecutionResultStatus.SUCCESS
    assert result.output == {"result": None}

    stale = restored.model_update(
        input_node=restored.input_node.model_update(source_node_id="missing")
    )
    with pytest.raises(ValueError, match="Source node 'missing'"):
        await engine.validate(stale)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_inferred_fields_reject_schema_drift(engine: WorkflowEngine):
    workflow = await engine.build_single_node_workflow(DefaultsNode)
    original_fields = workflow.input_node.params.fields.root

    for fields, message in (
        (
            FieldSchemaMappingValue.from_fields(
                required=IntegerValue,
                literal=JSONValue,
                generated=JSONValue,
            ),
            "field 'required' does not match",
        ),
        (
            FieldSchemaMappingValue(
                {
                    **original_fields,
                    **FieldSchemaMappingValue.from_fields(added=JSONValue).root,
                }
            ),
            "added:",
        ),
        (
            FieldSchemaMappingValue(
                {
                    name: field
                    for name, field in original_fields.items()
                    if name != "required"
                }
            ),
            "removed:",
        ),
    ):
        changed_input = workflow.input_node.model_update(
            params=workflow.input_node.params.model_update(fields=fields)
        )
        changed = workflow.model_update(input_node=changed_input)
        with pytest.raises(ValueError, match=message):
            await engine.validate(changed)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_expanded_inferred_workflow_can_be_revalidated(engine: WorkflowEngine):
    workflow = await engine.build_single_node_workflow(DefaultsNode)
    validated = await engine.validate(workflow)
    expanded = validated.expand_node("node", validated)

    assert expanded.input_node.source_node_id is None
    await engine.validate(expanded)
    restored = Workflow.model_validate_json(expanded.model_dump_json())
    await engine.validate(restored)
