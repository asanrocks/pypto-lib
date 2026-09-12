# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You should refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The generic L3 rank-dispatch loop.

Every ``l3_*`` orchestrator is one shape: rank-stacked parameters in,
``pld.window`` buffers rebound per rank, one callee dispatch per rank with
``device=r``. The rank loop itself never varies — only the per-rank call
does — so it lives here once as an expansion and each orchestrator supplies
its per-rank body as a callable::

    rank_loop(lambda r: my_kernel(*stacks[r], *windows(bufs), r, device=r))

The callable's call is emitted at the occurrence (an expression statement in
the expansion body), the windows it rebinds ride inline in the call
arguments until the canonicalizer hoists them — the binding-nesting slack
the tier-2 verifier lane absorbs. Window *allocations* stay named bindings
in the orchestrator: they run once, before the loop, and hoisting them into
the loop body would duplicate the alloc per rank.
"""

from typing import Any
from collections.abc import Callable
import pypto.language as pl
import pypto.language.distributed as pld

__all__ = ["rank_loop"]


@pl.expand
def rank_loop(body: Callable[..., Any]):
    """Execute ``body(r)`` once per rank of the distributed world."""
    for r in pl.range(pld.world_size()):
        body(r)
