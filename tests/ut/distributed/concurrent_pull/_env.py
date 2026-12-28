# SPDX-License-Identifier: Apache-2.0
"""Make the pull-before-prefill-finishes code importable in unit tests.

Import this module before the code under test, as the tests in this package
do. It reuses the mocks of the ascend_store tests for torch, vLLM and
Mooncake, and adds what ``mooncake_connector`` imports.
"""

# Standard
import os
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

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


def _submodule(name: str, **attributes: object) -> None:
    """Register a mocked vLLM submodule, unless the mocks already provide it."""
    if name in sys.modules:
        return
    module = MagicMock()
    for key, value in attributes.items():
        setattr(module, key, value)
    sys.modules[name] = module


def _package(name: str, path: str) -> None:
    """Register ``name`` as a package whose files come from ``path``."""
    if name in sys.modules and getattr(sys.modules[name], "__path__", None) == [path]:
        return
    module = types.ModuleType(name)
    module.__path__ = [path]
    module.__package__ = name
    sys.modules[name] = module


def _prepare_for_mocked_vllm() -> None:
    if not mock_deps._MOCK_VLLM_DEPS:
        return

    # The ascend_store mocks install an empty package in place of
    # vllm_ascend.distributed.kv_transfer. Point it at the real directory.
    package = sys.modules["vllm_ascend.distributed.kv_transfer"]
    package.__path__ = [_KV_TRANSFER_DIR]  # type: ignore[attr-defined]
    utils_pkg = sys.modules["vllm_ascend.distributed.kv_transfer.utils"]
    utils_pkg.__path__ = [os.path.join(_KV_TRANSFER_DIR, "utils")]  # type: ignore[attr-defined]

    distributed_utils = sys.modules["vllm_ascend.distributed.utils"]
    for name in ("get_decode_context_model_parallel_rank", "get_decode_context_model_parallel_world_size"):
        if not hasattr(distributed_utils, name):
            setattr(distributed_utils, name, lambda: 0)

    # mooncake_connector imports these from the real vllm_ascend package,
    # whose files pull in more than the CPU tests provide.
    _submodule("vllm_ascend.ascend_config")
    _submodule("vllm_ascend.core")
    _submodule("vllm_ascend.core.kv_cache_interface")
    _submodule(
        "vllm_ascend.utils",
        enable_custom_op=lambda *args, **kwargs: None,
        enable_sfa_dcp_replicated_indexer=lambda vllm_config: False,
        get_kv_cache_tensor_layers=lambda *args, **kwargs: None,
        model_uses_sfa_sparse=lambda model_config: False,
    )
    # utils.utils reads one helper of the mocked parallel_state module.
    parallel_state = sys.modules.get("vllm_ascend.distributed.parallel_state")
    if parallel_state is not None and not hasattr(parallel_state, "get_p_tp_group"):
        parallel_state.get_p_tp_group = MagicMock()  # type: ignore[attr-defined]

    # The transfer files themselves: a real package, so concurrent_pull and
    # mooncake_connector resolve inside it.
    _package("vllm_ascend.distributed.kv_transfer.kv_p2p", os.path.join(_KV_TRANSFER_DIR, "kv_p2p"))

    # Submodules that mooncake_connector imports. Their parents are already
    # mocks, which Python cannot look submodules up in.
    _submodule("vllm.distributed.kv_transfer.kv_connector.utils", BlockIds=tuple[list[int], ...])
    _submodule("vllm.distributed.parallel_state")
    _submodule("vllm.distributed.utils")
    _submodule("vllm.utils.network_utils")
    _submodule("vllm.v1.core.sched.output")
    _submodule("vllm.v1.kv_cache_interface")
    _submodule(
        "vllm.v1.request",
        RequestStatus=SimpleNamespace(FINISHED_LENGTH_CAPPED="finished_length_capped"),
    )


_prepare_for_mocked_vllm()
