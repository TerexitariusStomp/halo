#!/usr/bin/env python
"""Register ``more_allocation_wc`` (paced compact White Circle rewards), then run stock environmental GRPO."""

import lessmore.wc_integration  # noqa: F401
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    with_distributed_teardown(main)()
