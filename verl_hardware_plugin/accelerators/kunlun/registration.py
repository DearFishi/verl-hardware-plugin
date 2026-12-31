# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Register Kunlun components when imported."""

import logging
import os

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

try:
    from verl_hardware_plugin.accelerators.kunlun.engines import fsdp_kunlun  # noqa: F401
except Exception as exc:
    logger.debug("Kunlun FSDP engine registration failed: %s", exc)

try:
    from verl_hardware_plugin.accelerators.kunlun.engines import megatron_kunlun  # noqa: F401
except Exception as exc:
    logger.debug("Kunlun Megatron engine registration failed: %s", exc)
