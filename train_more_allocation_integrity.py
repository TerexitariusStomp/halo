#!/usr/bin/env python
"""Register ``more_allocation_wc`` (paced compact White Circle rewards), then run stock environmental GRPO."""

import os

# This run's prompt preprocessing is tiny (1,800 rows), but the default multi-worker datasets map
# forks after torch/CUDA and the model loader have touched native state. On the H200 training image
# that combination intermittently killed a worker in the follow-up filter pass. Keep preprocessing
# in-process; White Circle scoring is unaffected because it already runs lazily per rollout reward.
os.environ.setdefault("HALO_DATASET_NUM_PROC", "1")

import lessmore.wc_integration  # noqa: F401,E402
from halo.entrypoints.script import with_distributed_teardown  # noqa: E402
from scripts.training.grpo.environmental import main  # noqa: E402

if __name__ == "__main__":
    with_distributed_teardown(main)()
