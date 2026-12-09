#!/usr/bin/env python
"""Register ``more_allocation``, then run the stock environmental-GRPO entry point."""

import lessmore.environment  # noqa: F401
import lessmore.wc_integration  # noqa: F401
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    with_distributed_teardown(main)()
