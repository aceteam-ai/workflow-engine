"""LocalContext artifact paths for namespaced nested node ids."""

from pathlib import Path

import pytest

from workflow_engine.contexts.local import LocalContext
from workflow_engine.nodes.constant import ConstantInteger, ConstantIntegerNode


@pytest.mark.unit
async def test_nested_node_artifacts_create_parent_directories(tmp_path: Path):
    # Embedded sub-workflows namespace node ids with slashes ("each/input").
    # Their artifacts must not require the caller to pre-create directories.
    context = LocalContext(base_dir=str(tmp_path))
    node = ConstantIntegerNode(
        type="ConstantInteger",
        id="each/input",
        params=ConstantInteger.from_value(1),
    )

    await context.on_node_start(
        node=node,
        input_type=node.static_input_type(),
        output_type=node.static_output_type(),
        input={},
    )

    assert Path(context.get_node_input_path(node.id)).exists()
