# Minimal repro hunt: which pattern makes ConvertToSSA derive iter_args on a
# pl.unroll loop (which then crashes the printer: "ForKind::Unroll does not
# support iter_args/init_values")?


import pypto.language as pl
import pypto.ir as ir
from pypto.pypto_core import passes as pl_passes


def try_case(name, body):
    @pl.jit
    def k(x: pl.Tensor[[8, 64], pl.BF16], out: pl.Out[pl.Tensor[[8, 64], pl.BF16]]):
        body(x, out)
        return out

    prog = ir.Program([k], k.name, ir.Span.unknown())
    p = pl_passes.PassPipeline()
    p.add_pass(pl_passes.inline_functions())
    p.add_pass(pl_passes.convert_to_ssa())
    try:
        p.run(prog)
        print(f"{name}: OK")
    except Exception as e:
        print(f"{name}: FAIL — {str(e).splitlines()[0][:120]}")


# 1. const-extent tensor rebound inside unroll (the sparse_blk_* shape)
def const_rebind(x, out):
    buf = pl.create_tensor([64, 1], dtype=pl.FP32)
    for h in pl.unroll(2):
        chunk = x[0:8, 0:1]
        buf = pl.assemble(buf, chunk, [h * 8, 0])
    out[0:8, 0:8] = pl.cast(pl.row_expand(buf[0:8, 0:1], pl.full([8, 1], dtype=pl.FP32, value=1.0)), pl.BF16)


# 2. staged-extent tensor (via tensor.dim) rebound inside unroll
def staged_rebind(x, out):
    t = pl.tensor.dim(x, 0)
    buf = pl.create_tensor([t * 8, 1], dtype=pl.FP32)
    for h in pl.unroll(2):
        chunk = x[0:8, 0:1]
        buf = pl.assemble(buf, chunk, [h * 8, 0])
    out[0:8, 0:8] = pl.cast(pl.row_expand(buf[0:8, 0:1], pl.full([8, 1], dtype=pl.FP32, value=1.0)), pl.BF16)


# 3. staged-extent tensor rebound inside unroll, twice per body (o_packed_heads shape)
def staged_rebind2(x, out):
    t = pl.tensor.dim(x, 0)
    buf = pl.create_tensor([t * 8, 1], dtype=pl.FP32)
    for h in pl.unroll(2):
        chunk = x[0:8, 0:1]
        buf = pl.assemble(buf, chunk, [h * 8, 0])
        buf = pl.assemble(buf, chunk, [h * 8 + 4, 0])
    out[0:8, 0:8] = pl.cast(pl.row_expand(buf[0:8, 0:1], pl.full([8, 1], dtype=pl.FP32, value=1.0)), pl.BF16)


# 4. unroll nested inside spmd with staged count (the real qk_pv shape)
def staged_spmd_unroll(x, out):
    t = pl.tensor.dim(x, 0)
    buf = pl.create_tensor([t * 8, 1], dtype=pl.FP32)
    with pl.spmd(t, name_hint="outer") as tid:
        i = pl.tile.get_block_idx()
        for h in pl.unroll(2):
            chunk = x[i : i + 1, 0:1]
            buf = pl.assemble(buf, chunk, [h * 8, 0])
    out[0:8, 0:8] = pl.cast(pl.row_expand(buf[0:8, 0:1], pl.full([8, 1], dtype=pl.FP32, value=1.0)), pl.BF16)


try_case("1 const-extent rebind in unroll", const_rebind)
try_case("2 staged-extent rebind in unroll", staged_rebind)
try_case("3 staged-extent double rebind in unroll", staged_rebind2)
try_case("4 staged spmd + unroll rebind", staged_spmd_unroll)
