# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You should refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The MoE all-to-all window ring shared by every ``l3_*`` orchestrator.

Every traced FWD/layer/MTP orchestrator allocates the same eight
inter-rank exchange windows once, then hands each per-rank kernel its
``MoeWindows`` views inside the ``rank_loop`` lambda. The buffer set and
the view order are the ``MoeWindows`` field order — one spelling, shared.

``alloc_moe_ring()`` emits the eight ``pld.alloc_window_buffer``
statements at its call position and ``ring.views()`` the eight
``pld.window`` statements at the lambda's call position, so replacing
the hand-written blocks is statement-identical in the traced IR — the
helper is ordinary host code executing inside the trace, not a new
construct.
"""

import dataclasses
from typing import Any

import pypto.language as pl
import pypto.language.distributed as pld

# the corpus's pack base: a plain frozen dataclass is enough here (ptr facades only)

from moe import AUX_PAD, D, IDX_PAD, N_LOCAL, N_RANKS, N_ROUTES, RECV_MAX


@dataclasses.dataclass
class MoeRing:
    """The eight MoE exchange windows allocated once per orchestration."""

    recv_meta: Any
    recv_x: Any
    recv_aux: Any
    recv_route: Any
    arrived: Any
    data_arrived: Any
    routed_y: Any
    combine_arrived: Any

    def views(self) -> tuple[Any, ...]:
        """The per-rank window views, in ``MoeWindows`` field order."""
        return (
            pld.window(self.recv_meta, [N_RANKS, N_LOCAL], dtype=pl.INT32),
            pld.window(self.recv_x, [N_LOCAL * RECV_MAX, D], dtype=pl.INT8),
            pld.window(self.recv_aux, [N_LOCAL * RECV_MAX, AUX_PAD], dtype=pl.FP32),
            pld.window(self.recv_route, [N_LOCAL * RECV_MAX, IDX_PAD], dtype=pl.INT32),
            pld.window(self.arrived, [N_RANKS, 1], dtype=pl.INT32),
            pld.window(self.data_arrived, [N_RANKS, 1], dtype=pl.INT32),
            pld.window(self.routed_y, [N_ROUTES, D], dtype=pl.BF16),
            pld.window(self.combine_arrived, [N_RANKS, 1], dtype=pl.INT32),
        )


@pl.expand
def alloc_moe_ring() -> MoeRing:
    """Allocate the MoE exchange windows at the call position.

    An expansion (not a plain helper): the eight alloc_window_buffer
    statements emit as named Lets in the caller's frame exactly where the
    hand-written blocks did, and the ring pack crosses the expansion edge.
    A plain helper would leave the alloc expressions detached (a host
    dataclass binding emits no IR), inlining them into the first window
    expression instead.
    """
    recv_meta_buf = pld.alloc_window_buffer([N_RANKS, N_LOCAL], dtype=pl.INT32)
    recv_x_buf = pld.alloc_window_buffer([N_LOCAL * RECV_MAX, D], dtype=pl.INT8)
    recv_aux_buf = pld.alloc_window_buffer([N_LOCAL * RECV_MAX, AUX_PAD], dtype=pl.FP32)
    recv_route_buf = pld.alloc_window_buffer([N_LOCAL * RECV_MAX, IDX_PAD], dtype=pl.INT32)
    arrived_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
    data_arrived_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
    routed_y_buf_buf = pld.alloc_window_buffer([N_ROUTES, D], dtype=pl.BF16)
    combine_arrived_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
    return MoeRing(
        recv_meta=recv_meta_buf,
        recv_x=recv_x_buf,
        recv_aux=recv_aux_buf,
        recv_route=recv_route_buf,
        arrived=arrived_buf,
        data_arrived=data_arrived_buf,
        routed_y=routed_y_buf_buf,
        combine_arrived=combine_arrived_buf,
    )
