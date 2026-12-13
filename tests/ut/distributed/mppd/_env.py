# SPDX-License-Identifier: Apache-2.0
"""Make the connector that combines the KV pool and the PD transfer importable.

Import this module before the connector, as the tests in this package do.
It reuses the mocks of the ascend_store tests for torch and vLLM, and adds
what ``ascend_multi_connector`` imports.
"""

# Standard
import os
import sys
import types

# First Party
import tests.ut.distributed.ascend_store._mock_deps as mock_deps

_KV_TRANSFER_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "..",
        "..",
        "..",
        "vllm_ascend",
        "distributed",
        "kv_transfer",
    )
)


def _prepare_for_mocked_vllm() -> None:
    if not mock_deps._MOCK_VLLM_DEPS:
        return

    # The ascend_store mocks install an empty package in place of
    # vllm_ascend.distributed.kv_transfer. Point it at the real directory.
    package = sys.modules["vllm_ascend.distributed.kv_transfer"]
    package.__path__ = [_KV_TRANSFER_DIR]  # type: ignore[attr-defined]

    class MultiConnector:
        """Stands in for vLLM's MultiConnector."""

    multi_connector = types.ModuleType("vllm.distributed.kv_transfer.kv_connector.v1.multi_connector")
    multi_connector.MultiConnector = MultiConnector  # type: ignore[attr-defined]
    sys.modules[multi_connector.__name__] = multi_connector

    class MooncakeLayerwiseConnector:
        """Stands in for the layerwise connector that AscendMultiConnector looks for."""

    layerwise = types.ModuleType("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector")
    layerwise.MooncakeLayerwiseConnector = MooncakeLayerwiseConnector  # type: ignore[attr-defined]
    sys.modules[layerwise.__name__] = layerwise


_prepare_for_mocked_vllm()
