# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Kunlun platform implementation.

Kunlun XPUs are CUDA-compatible, so torch.cuda.is_available() returns True
even on Kunlun hardware. To distinguish Kunlun from NVIDIA during auto-detection,
an optional SMI command check (xpu-smi) can be enabled.

Key design decisions for Kunlun:
- device_name: "cuda" (Kunlun is CUDA-compatible, uses torch.cuda.*)
- vendor_name: "kunlun" (distinguishes from "nvidia" in engine lookup)
- communication_backend: "nccl" (standard NCCL works on Kunlun)
- is_platform_available: uses xpu-smi to distinguish from NVIDIA hardware
- ray_resource_name: "GPU" (standard GPU scheduling)

Since Kunlun and NVIDIA share the "cuda" device type, the engine registry uses
the (device="cuda", vendor="kunlun") key to select Kunlun-specific engines.
Without vendor distinction, Kunlun would fall back to NVIDIA's engines.

Example usage:
    export VERL_PLATFORM=kunlun
    python -m verl.trainer.main --config config.yaml

    # Or let auto-detection handle it (requires xpu-smi in PATH)
    python -m verl.trainer.main --config config.yaml
"""

import logging
import os
from contextlib import contextmanager
from types import ModuleType
from typing import Any, Optional

import torch

from verl.plugin.platform.platform_base import PlatformBase
from verl.plugin.platform.platform_manager import PlatformRegistry

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


@PlatformRegistry.register(platform="kunlun")
class PlatformKunlun(PlatformBase):
    """Platform backend for Kunlun XPUs.

    Kunlun XPUs expose a CUDA-compatible interface, so this platform uses
    torch.cuda underneath. The is_available() method supports an optional
    SMI-based hardware check to distinguish Kunlun from NVIDIA.
    """

    # ------------------------------------------------------------------
    # Core device management
    # ------------------------------------------------------------------

    @property
    def device_name(self) -> str:
        return "cuda"

    @property
    def vendor_name(self) -> str:
        return "kunlun"

    @property
    def device_module(self) -> ModuleType:
        return torch.cuda

    def is_available(self) -> bool:
        return torch.cuda.is_available()

    def is_platform_available(self, use_smi_check: bool = False) -> bool:
        """Determine if the current machine has Kunlun hardware.

        Since Kunlun is CUDA-compatible, torch.cuda.is_available() returns True
        on both Kunlun and NVIDIA machines. The only reliable way to distinguish
        them is the xpu-smi command (Kunlun's equivalent of nvidia-smi).

        Detection logic:
        1. If torch.cuda is not available at all → False
        2. If use_smi_check=True → check if xpu-smi exists and exits 0
        3. If use_smi_check=False → True (assume CUDA = Kunlun)

        The use_smi_check=True path is used during first-time auto-detection.
        In subsequent calls (runtime checks), use_smi_check=False is typical.
        """
        if not torch.cuda.is_available():
            return False
        if use_smi_check:
            return self.check_smi_command("xpu-smi")
        return True

    def current_device(self) -> int:
        return torch.cuda.current_device()

    def device_count(self) -> int:
        return torch.cuda.device_count()

    def set_device(self, device_index: int) -> None:
        torch.cuda.set_device(device_index)

    def synchronize(self, device_index: Optional[int] = None) -> None:
        if device_index is not None:
            torch.cuda.synchronize(device_index)
        else:
            torch.cuda.synchronize()

    # ------------------------------------------------------------------
    # Random number generator
    # ------------------------------------------------------------------

    def manual_seed(self, seed: int) -> None:
        torch.cuda.manual_seed(seed)

    def manual_seed_all(self, seed: int) -> None:
        torch.cuda.manual_seed_all(seed)

    # ------------------------------------------------------------------
    # Memory management
    # ------------------------------------------------------------------

    def set_allocator_settings(self, settings: str) -> None:
        try:
            torch.cuda.memory._set_allocator_settings(settings)
        except (AttributeError, RuntimeError):
            logger.warning("Failed to set CUDA allocator settings on MetaX")

    def empty_cache(self) -> None:
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Device properties
    # ------------------------------------------------------------------

    def get_device_capability(self, device_index: int = 0) -> tuple[Optional[int], Optional[int]]:
        if not torch.cuda.is_available():
            return None, None
        return torch.cuda.get_device_capability(device_index)

    # ------------------------------------------------------------------
    # Distributed communication
    # ------------------------------------------------------------------

    def communication_backend_name(self) -> str:
        return "nccl"

    def visible_devices_envvar(self) -> str:
        return "CUDA_VISIBLE_DEVICES"

    # ------------------------------------------------------------------
    # Ray integration
    # ------------------------------------------------------------------

    def ray_resource_name(self) -> str:
        return "GPU"

    def ray_resource_options(self, num_gpus: float) -> dict[str, Any]:
        return {"num_gpus": num_gpus}

    def ray_noset_envvars(self) -> list[str]:
        return ["RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES"]

    # ------------------------------------------------------------------
    # IPC support
    # ------------------------------------------------------------------

    def is_ipc_supported(self) -> bool:
        return True

    # ------------------------------------------------------------------
    # Profiling helpers
    # ------------------------------------------------------------------

    @contextmanager
    def nvtx_range(self, msg: str):
        torch.cuda.nvtx.range_push(msg)
        try:
            yield
        finally:
            torch.cuda.nvtx.range_pop()

    def profiler_start(self) -> None:
        torch.cuda.cudart().cudaProfilerStart()

    def profiler_stop(self) -> None:
        torch.cuda.cudart().cudaProfilerStop()

    # ------------------------------------------------------------------
    # Model patches
    # ------------------------------------------------------------------

    def apply_model_patches(self, model_type: str) -> None:
        pass

    # ------------------------------------------------------------------
    # Collective communication
    # ------------------------------------------------------------------

    def get_collective_module(self) -> Any:
        try:
            import cupy.cuda.nccl

            return cupy.cuda.nccl
        except ImportError:
            return None

    # ------------------------------------------------------------------
    # Low-level runtime API
    # ------------------------------------------------------------------

    def cudart(self) -> Any:
        return torch.cuda.cudart()
