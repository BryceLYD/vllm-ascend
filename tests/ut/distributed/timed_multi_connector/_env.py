# SPDX-License-Identifier: Apache-2.0
"""Make the connector that combines the KV pool and the push importable.

Import this module before the connector, as the tests in this package do.
It reuses the mocks of the ascend_store tests for torch and vLLM, and adds
what ``ascend_multi_connector`` imports.
"""

# Standard
import os
import sys
import types
from dataclasses import dataclass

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


def _stub(name: str, **attrs: object) -> None:
    """Register an empty module under ``name``, unless it was imported already."""
    if name in sys.modules:
        return
    module = types.ModuleType(name)
    module.__path__ = []
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module


def _prepare_for_mocked_vllm() -> None:
    if not mock_deps._MOCK_VLLM_DEPS:
        return

    # The ascend_store mocks install an empty package in place of
    # vllm_ascend.distributed.kv_transfer. Point it at the real directory.
    package = sys.modules["vllm_ascend.distributed.kv_transfer"]
    package.__path__ = [_KV_TRANSFER_DIR]  # type: ignore[attr-defined]

    # vLLM's MultiConnector, which AscendMultiConnector extends.
    @dataclass
    class MultiKVConnectorWorkerMetadata:
        """Stands in for the wrapper vLLM's core puts around the children's worker reports."""

        metadata: tuple

    class MultiConnector:
        """Stands in for vLLM's MultiConnector, with the two worker-report methods as vLLM has them."""

        def build_connector_worker_meta(self):
            """The children's reports in the children's order; None while every child reports nothing."""
            metadata_list = None
            for index, connector in enumerate(self._connectors):
                report = connector.build_connector_worker_meta()
                if metadata_list is None and report is not None:
                    metadata_list = [None] * index
                if metadata_list is not None:
                    metadata_list.append(report)
            return None if metadata_list is None else MultiKVConnectorWorkerMetadata(metadata=tuple(metadata_list))

        def update_connector_output(self, connector_output):
            """Give each child its own report, then put the wrapper back for whoever reads it next."""
            wrapper = connector_output.kv_connector_worker_meta
            assert wrapper is None or isinstance(wrapper, MultiKVConnectorWorkerMetadata), (
                f"vLLM's core stops the engine on anything but its wrapper: {wrapper!r}"
            )
            try:
                for index, connector in enumerate(self._connectors):
                    if wrapper is not None:
                        connector_output.kv_connector_worker_meta = wrapper.metadata[index]
                    connector.update_connector_output(connector_output)
            finally:
                connector_output.kv_connector_worker_meta = wrapper

    multi_connector = types.ModuleType("vllm.distributed.kv_transfer.kv_connector.v1.multi_connector")
    multi_connector.MultiConnector = MultiConnector  # type: ignore[attr-defined]
    multi_connector.MultiKVConnectorWorkerMetadata = MultiKVConnectorWorkerMetadata  # type: ignore[attr-defined]
    sys.modules[multi_connector.__name__] = multi_connector

    base = sys.modules["vllm.distributed.kv_transfer.kv_connector.v1.base"]
    if not hasattr(base, "supports_hma"):
        base.supports_hma = lambda connector: False  # type: ignore[attr-defined]

    # The helper modules AscendMultiConnector imports at module level.
    _stub("vllm_ascend.distributed.kv_transfer.kv_p2p")
    _stub("vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h")
    _stub(
        "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.dspark_context",
        uses_sfa_dspark_kv_transfer=lambda vllm_config: False,
    )
    for parent in (
        "vllm_ascend.distributed.kv_transfer.kv_pool",
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store",
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse",
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise",
    ):
        _stub(parent)
    _stub(
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.layout",
        has_hisparse_cache_layout=lambda kv_cache_config: None,
    )
    _stub(
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout",
        get_layerwise_reuse_layout=lambda kv_cache_config: None,
    )


_prepare_for_mocked_vllm()
