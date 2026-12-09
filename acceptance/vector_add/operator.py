"""Good controlled-fixture candidate: supplied-output fp32 vector addition."""

from asc.experimental import asctile
from asc.runtime.launcher import Launcher


@asctile.jit
def _add(
    a_ptr: asctile.GlobalAddress,
    b_ptr: asctile.GlobalAddress,
    out_ptr: asctile.GlobalAddress,
    n: int,
    tile: asctile.ConstExpr[int],
):
    a_gm = asctile.global_tensor(a_ptr, [n])
    b_gm = asctile.global_tensor(b_ptr, [n])
    out_gm = asctile.global_tensor(out_ptr, [n])
    tile_count = asctile.ceildiv(n, tile)
    for index in asctile.range(asctile.block_idx(), tile_count, asctile.block_num()):
        offset = index * tile
        valid = min(tile, n - offset)
        a = asctile.copy_in(a_gm, [offset], [tile], real_shape=[valid], pad_value=0)
        b = asctile.copy_in(b_gm, [offset], [tile], real_shape=[valid], pad_value=0)
        asctile.copy_out(a + b, out_gm, [offset], real_shape=[valid])


def launch(*, inputs, variant):
    if variant == "empty":
        return {"out": inputs["out"]}
    if variant != "tail":
        raise ValueError(f"unknown variant: {variant}")
    a = inputs["a"]
    b = inputs["b"]
    out = inputs["out"]
    n = 7
    tile = 8
    block_num = min(Launcher.get_core_num(), asctile.ceildiv(n, tile))
    _add[block_num](a, b, out, n, tile)
    return {"out": out}
