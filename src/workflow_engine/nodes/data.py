# workflow_engine/nodes/data.py
"""
Utility nodes to construct and deconstruct data objects.
"""

import json
from collections.abc import Mapping, Sequence
from decimal import Decimal
from functools import cached_property
from typing import ClassVar, Generic, NoReturn, Self, Type, TypeVar

from overrides import override
from pydantic import Field
from pydantic.fields import FieldInfo

from ..core import (
    Data,
    DataValue,
    Empty,
    ErrorClass,
    ExecutionContext,
    IntegerValue,
    JSONValue,
    Node,
    NodeException,
    NodeTypeInfo,
    Params,
    SequenceValue,
    StringMapValue,
    StringValue,
    ValidationContext,
    Value,
    ValueSchemaValue,
    ValueType,
)
from ..core.values import build_data_type, get_data_dict, get_data_field
from ..core.values.data import get_field_annotations

V = TypeVar("V", bound=Value)


def single_field_or_wrapped(data_type: type[Data]) -> ValueType:
    """
    Given a Data type, return the type of its single field if it has exactly
    one, otherwise ``DataValue[data_type]`` wrapping the whole thing. This
    also covers the zero-field case: a zero-field ``Data`` does not have
    exactly one field either, so it falls through to the wrapped form.

    Shared by ``ForEachNode``'s output-collapsing rule (``_output_element_type``,
    only called when the inner workflow has at least one output field) and
    ``AttemptNode``'s ``B`` rule for its ``Result[B]`` output.
    """
    fields = get_field_annotations(data_type)
    if len(fields) == 1:
        (field_type,) = fields.values()
        return field_type
    return DataValue[data_type]


################################################################################
# Sequences


class SequenceParams(Params):
    length: IntegerValue = Field(
        title="Length", description="The number of elements in the sequence."
    )


class SequenceData(Data, Generic[V]):
    sequence: SequenceValue[V] = Field(
        title="Sequence",
        description="The sequence of values.",
    )

    @classmethod
    def empty(cls) -> Self:
        sequence_type = get_data_field(cls, "sequence")
        assert sequence_type is not None
        assert issubclass(sequence_type, SequenceValue)
        return cls(sequence=sequence_type(root=()))


class GatherSequenceNode(Node[Data, SequenceData, SequenceParams]):
    """
    Creates a new sequence object of a given length.
    """

    TYPE_INFO: ClassVar[NodeTypeInfo] = NodeTypeInfo.from_parameter_type(
        display_name="Gather Sequence",
        description="Creates a new sequence object of a given length.",
        version="0.4.0",
        parameter_type=SequenceParams,
    )

    # The type of the elements in the sequence.
    # For now, this field is only available when the node is constructed
    # programmatically.
    # TODO: make this available at runtime
    element_type: ValueType = Field(default=Value, exclude=True)

    @cached_property
    def indices(self) -> Sequence[int]:
        return range(self.params.length.root)

    def key(self, index: int) -> str:
        return f"element_{index}"

    def title(self, index: int) -> str:
        """
        We display the indices as 1-based for readability.
        """
        return f"Item {index + 1}"

    def description(self, index: int) -> str:
        """
        We display the indices as 1-based for readability.
        """
        return f"The {index + 1} item in the sequence."

    @override
    async def dynamic_input_type(self, context: ValidationContext) -> Type[Data]:
        return build_data_type(
            name="GatherSequenceInput",
            fields={
                self.key(i): (
                    self.element_type,
                    FieldInfo(
                        title=self.title(i),
                        description=self.description(i),
                    ),
                )
                for i in self.indices
            },
        )

    @override
    async def dynamic_output_type(
        self, context: ValidationContext
    ) -> Type[SequenceData]:
        return SequenceData[self.element_type]

    @override
    async def run(
        self,
        *,
        context: ExecutionContext,
        input_type: Type[Data],
        output_type: Type[SequenceData],
        input: Data,
    ) -> SequenceData:
        input_dict = get_data_dict(input)
        return output_type(
            sequence=SequenceValue[self.element_type](
                root=[input_dict[self.key(i)] for i in self.indices]
            )
        )


class ExpandSequenceNode(Node[SequenceData, Data, SequenceParams]):
    """
    Extracts a sequence of elements to a data object.
    """

    TYPE_INFO: ClassVar[NodeTypeInfo] = NodeTypeInfo.from_parameter_type(
        display_name="Expand Sequence",
        description="Extracts a sequence of elements to a data object.",
        version="0.4.0",
        parameter_type=SequenceParams,
    )

    # The type of the element to extract.
    # For now, this field is only available when the node is constructed
    # programmatically.
    # TODO: make this available at runtime
    element_type: ValueType = Value

    def key(self, index: int) -> str:
        return f"element_{index}"

    def title(self, index: int) -> str:
        """
        We display the indices as 1-based for readability.
        """
        return f"Item {index + 1}"

    def description(self, index: int) -> str:
        """
        We display the indices as 1-based for readability.
        """
        return f"The {index + 1} item in the sequence."

    @cached_property
    def indices(self) -> Sequence[int]:
        return range(self.params.length.root)

    @override
    async def dynamic_input_type(
        self, context: ValidationContext
    ) -> Type[SequenceData]:
        return SequenceData[self.element_type]

    @override
    async def dynamic_output_type(self, context: ValidationContext) -> Type[Data]:
        return build_data_type(
            name="ExpandSequenceOutput",
            fields={
                self.key(i): (
                    self.element_type,
                    FieldInfo(title=self.title(i), description=self.description(i)),
                )
                for i in self.indices
            },
        )

    @override
    async def run(
        self,
        *,
        context: ExecutionContext,
        input_type: Type[SequenceData],
        output_type: Type[Data],
        input: SequenceData,
    ) -> Data:
        N = self.params.length.root
        assert len(input.sequence) == N, (
            f"Expected sequence of length {N}, but got {len(input.sequence)}"
        )
        return output_type(**{self.key(i): input.sequence[i] for i in range(N)})


################################################################################
# Mappings


class MappingParams(Params):
    keys: SequenceValue[StringValue] = Field(
        title="Keys",
        description="The keys of the mapping.",
    )


class MappingData(Data, Generic[V]):
    mapping: StringMapValue[V] = Field(
        title="Mapping",
        description="The mapping of keys to values.",
    )


class GatherMappingNode(Node[Data, MappingData, MappingParams]):
    """
    Creates a new mapping object from the inputs to this node.

    Example:
        >>> node = GatherMappingNode.from_keys("node_id", ["a", "b", "c"])
        >>> node.run(context, input={"a": 1, "b": 2, "c": 3}).model_dump()
        {"mapping": {"a": 1, "b": 2, "c": 3}}
    """

    TYPE_INFO: ClassVar[NodeTypeInfo] = NodeTypeInfo.from_parameter_type(
        display_name="GatherMapping",
        description="Creates a new mapping object from the inputs to this node.",
        version="0.4.0",
        parameter_type=MappingParams,
    )

    # The type of the values in the mapping.
    # For now, this field is only available when the node is constructed
    # programmatically.
    # TODO: make this serializable/deserializable
    value_type: ValueType = Value

    @override
    async def dynamic_input_type(self, context: ValidationContext) -> Type[Data]:
        return build_data_type(
            name="GatherMappingInput",
            fields={
                key.root: (
                    self.value_type,
                    FieldInfo(title=key.root),
                )
                for key in self.params.keys
            },
        )

    @override
    async def dynamic_output_type(
        self, context: ValidationContext
    ) -> Type[MappingData]:
        return MappingData[self.value_type]

    @override
    async def run(
        self,
        *,
        context: ExecutionContext,
        input_type: Type[Data],
        output_type: Type[MappingData],
        input: Data,
    ) -> MappingData:
        return output_type(
            mapping=StringMapValue[self.value_type](
                {key.root: getattr(input, key.root) for key in self.params.keys}
            )
        )


class ExpandMappingNode(Node[MappingData, Data, MappingParams]):
    """
    Extracts values from a mapping object at specific keys.

    Example:
        >>> node = ExpandMappingNode.from_keys("node_id", ["a", "b", "c"])
        >>> node.run(context, input={"mapping": {"a": 1, "b": 2, "c": 3}}).model_dump()
        {"a": 1, "b": 2, "c": 3}
    """

    TYPE_INFO: ClassVar[NodeTypeInfo] = NodeTypeInfo.from_parameter_type(
        display_name="Expand Mapping",
        description="Extracts values from a mapping object at specific keys.",
        version="0.4.0",
        parameter_type=MappingParams,
    )

    # The type of the values in the mapping.
    # For now, this field is only available when the node is constructed
    # programmatically.
    # TODO: make this serializable/deserializable
    value_type: ValueType = Value

    @override
    async def dynamic_input_type(self, context: ValidationContext) -> Type[MappingData]:
        return MappingData[self.value_type]

    @override
    async def dynamic_output_type(self, context: ValidationContext) -> Type[Data]:
        return build_data_type(
            name="ExpandMappingOutput",
            fields={
                key.root: (
                    self.value_type,
                    FieldInfo(title=key.root),
                )
                for key in self.params.keys
            },
        )

    @override
    async def run(
        self,
        *,
        context: ExecutionContext,
        input_type: Type[MappingData],
        output_type: Type[Data],
        input: MappingData,
    ) -> Data:
        return output_type(**{key.root: input.mapping[key] for key in self.params.keys})


################################################################################
# Data nodes


D = TypeVar("D", bound=Data)


class NestedData(Data, Generic[D]):
    """
    A data type that contains a nested data object.
    """

    data: DataValue[D] = Field(title="Data", description="The nested data object.")


class GatherDataNode(Node[Data, NestedData, Empty]):
    """
    A node that gathers a data object from the inputs to this node.

    Example:
        >>> node = GatherDataNode.from_data_type("node_id", Data)
        >>> node.run(context, input={"a": 1, "b": 2, "c": 3}).model_dump()
        {"data": {"a": 1, "b": 2, "c": 3}}
    """

    TYPE_INFO: ClassVar[NodeTypeInfo] = NodeTypeInfo.from_parameter_type(
        display_name="GatherData",
        description="A node that gathers a data object from the inputs to this node.",
        version="0.4.0",
        parameter_type=Empty,
    )

    # The type of the element to extract.
    # For now, this field is only available when the node is constructed
    # programmatically.
    # TODO: make this serializable/deserializable
    data_type: Type[Data] = Field(default=Data, exclude=True)

    @override
    async def dynamic_input_type(self, context: ValidationContext) -> Type[Data]:
        return self.data_type

    @override
    async def dynamic_output_type(self, context: ValidationContext) -> Type[NestedData]:
        return NestedData[self.data_type]

    @override
    async def run(
        self,
        *,
        context: ExecutionContext,
        input_type: Type[Data],
        output_type: Type[NestedData],
        input: Data,
    ) -> NestedData:
        return NestedData[self.data_type](data=DataValue[self.data_type](root=input))


class ExpandDataNode(Node[NestedData, Data, Empty]):
    """
    A node that expands a nested data object into its individual fields.

    Example:
        >>> node = ExpandDataNode.from_data_type("node_id", Data)
        >>> node.run(context, input={"data": {"a": 1, "b": 2, "c": 3}}).model_dump()
        {"a": 1, "b": 2, "c": 3}
    """

    TYPE_INFO: ClassVar[NodeTypeInfo] = NodeTypeInfo.from_parameter_type(
        display_name="ExpandData",
        description="A node that expands a nested data object into its individual fields.",
        version="0.4.0",
        parameter_type=Empty,
    )

    # The type of the nested data object.
    # For now, this field is only available when the node is constructed
    # programmatically.
    # TODO: make this serializable/deserializable
    data_type: Type[Data] = Field(default=Data, exclude=True)

    @override
    async def dynamic_input_type(self, context: ValidationContext) -> Type[NestedData]:
        return NestedData[self.data_type]

    @override
    async def dynamic_output_type(self, context: ValidationContext) -> Type[Data]:
        return self.data_type

    @override
    async def run(
        self,
        *,
        context: ExecutionContext,
        input_type: Type[NestedData],
        output_type: Type[Data],
        input: NestedData,
    ) -> Data:
        return input.data.root


class LengthParams(Params):
    element_schema: ValueSchemaValue = Field(
        title="Element Schema", description="The value schema of each sequence item."
    )


class LengthOutput(Data):
    length: IntegerValue = Field(
        title="Length", description="The number of items in the sequence."
    )


class LengthNode(Node[SequenceData, LengthOutput, LengthParams]):
    TYPE_INFO: ClassVar[NodeTypeInfo] = NodeTypeInfo.from_parameter_type(
        display_name="Length",
        description="Counts the items in a sequence, including an empty sequence.",
        version="1.0.0",
        parameter_type=LengthParams,
    )

    @cached_property
    def element_type(self) -> type[Value]:
        return self.params.element_schema.root.to_value_cls()

    @override
    async def dynamic_input_type(
        self, context: ValidationContext
    ) -> type[SequenceData]:
        return SequenceData[self.element_type]

    @classmethod
    @override
    def static_output_type(cls) -> type[LengthOutput]:
        return LengthOutput

    @override
    async def run(
        self,
        *,
        context: ExecutionContext,
        input_type: type[SequenceData],
        output_type: type[LengthOutput],
        input: SequenceData,
    ) -> LengthOutput:
        return output_type(length=IntegerValue(len(input.sequence)))


################################################################################
# JSON


def _reject_json_constant(token: str) -> NoReturn:
    # Python's json module accepts NaN, Infinity and -Infinity by default.
    # None of them are valid JSON, so reject them instead of letting the
    # resulting float fail deep inside JSONValue's union validator.
    raise ValueError(f"{token} is not valid JSON")


def _json_type_name(value: object) -> str:
    """Describe a parsed JSON value with JSON's own type names."""
    if isinstance(value, Mapping):
        return "object"
    if isinstance(value, (list, tuple)):
        return "array"
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, Decimal)):
        return "number"
    if isinstance(value, str):
        return "string"
    return type(value).__name__


class ParseJSONInput(Data):
    text: StringValue = Field(
        title="Text",
        description="A string containing a JSON document.",
    )


class ParseJSONOutput(Data):
    value: JSONValue = Field(
        title="Value",
        description="The parsed JSON value.",
    )


class ParseJSONNode(Node[ParseJSONInput, ParseJSONOutput, Empty]):
    """Parse a JSON string into a JSON value."""

    TYPE_INFO: ClassVar[NodeTypeInfo] = NodeTypeInfo.from_parameter_type(
        display_name="Parse JSON",
        description="Parses a JSON string into a JSON value.",
        version="0.1.0",
        parameter_type=Empty,
    )

    @classmethod
    @override
    def static_input_type(cls) -> Type[ParseJSONInput]:
        return ParseJSONInput

    @classmethod
    @override
    def static_output_type(cls) -> Type[ParseJSONOutput]:
        return ParseJSONOutput

    @override
    async def run(
        self,
        *,
        context: ExecutionContext,
        input_type: Type[ParseJSONInput],
        output_type: Type[ParseJSONOutput],
        input: ParseJSONInput,
    ) -> ParseJSONOutput:
        try:
            # parse_float=Decimal keeps every decimal digit the document
            # contains; the default float parser rounds it before JSONValue
            # (which stores numbers as Decimal) ever sees it. It also keeps
            # values like 1e400 finite instead of overflowing to inf.
            parsed = json.loads(
                input.text.root,
                parse_float=Decimal,
                parse_constant=_reject_json_constant,
            )
        except json.JSONDecodeError as e:
            raise NodeException.for_user(
                f"Invalid JSON: {e.msg} (line {e.lineno}, column {e.colno})",
                node=self,
                error_class=ErrorClass.VALIDATION,
            ) from e
        except ValueError as e:
            raise NodeException.for_user(
                f"Invalid JSON: {e}",
                node=self,
                error_class=ErrorClass.VALIDATION,
            ) from e
        return output_type(value=JSONValue(parsed))


class JSONGetParams(Params):
    key: StringValue = Field(
        title="Key",
        description="The key to read from a JSON object.",
    )


class JSONGetInput(Data):
    value: JSONValue = Field(
        title="Value",
        description="The JSON value to read from.",
    )


class JSONGetOutput(Data):
    value: JSONValue = Field(
        title="Value",
        description="The value at the requested key.",
    )


class JSONGetNode(Node[JSONGetInput, JSONGetOutput, JSONGetParams]):
    """Read one key from a JSON object."""

    TYPE_INFO: ClassVar[NodeTypeInfo] = NodeTypeInfo.from_parameter_type(
        display_name="JSON Get",
        description="Reads one key from a JSON object.",
        version="0.1.0",
        parameter_type=JSONGetParams,
    )

    @classmethod
    @override
    def static_input_type(cls) -> Type[JSONGetInput]:
        return JSONGetInput

    @classmethod
    @override
    def static_output_type(cls) -> Type[JSONGetOutput]:
        return JSONGetOutput

    @override
    async def run(
        self,
        *,
        context: ExecutionContext,
        input_type: Type[JSONGetInput],
        output_type: Type[JSONGetOutput],
        input: JSONGetInput,
    ) -> JSONGetOutput:
        key = self.params.key.root
        root = input.value.root
        if not isinstance(root, Mapping):
            raise NodeException.for_user(
                f"Cannot read key {key!r} from a JSON {_json_type_name(root)}; "
                "expected a JSON object.",
                node=self,
                error_class=ErrorClass.VALIDATION,
            )
        if key not in root:
            raise NodeException.for_user(
                f"JSON object has no key {key!r}; available keys: {sorted(root)}",
                node=self,
                error_class=ErrorClass.VALIDATION,
            )
        return output_type(value=JSONValue(root[key]))


__all__ = [
    "ExpandDataNode",
    "ExpandMappingNode",
    "ExpandSequenceNode",
    "GatherDataNode",
    "GatherMappingNode",
    "GatherSequenceNode",
    "JSONGetNode",
    "LengthNode",
    "ParseJSONNode",
    "single_field_or_wrapped",
]
