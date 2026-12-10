import sys
import numpy as np
from aie.iron import Kernel, ObjectFifo, Program, Runtime, Worker
from aie.iron.placers import SequentialPlacer
from aie.iron.device import NPU2Col4, Tile
from aie.iron.controlflow import range_
from aie.helpers.taplib import TensorAccessPattern


def build_gemm(M=256, N=1024, K=2304, n_cols=4, n_rows=4):
    m, k, n = 16, 64, 256
    Mt = M // (n_rows * m)       # 4 for M=256
    Kt = K // k                  # 36 for K=2304
    b_tile_bytes = (k * n) // 2  # 8,192 B (exact power of 2!)

    A_ty = np.ndarray[(M * K,), np.dtype[np.int8]]
    B_ty = np.ndarray[(n_cols * Kt * b_tile_bytes,), np.dtype[np.uint8]]
    C_ty = np.ndarray[(M * N,), np.dtype[np.uint16]]

    a_tile_ty = np.ndarray[(m * k,), np.dtype[np.int8]]              # 1 KB
    b_col_ty  = np.ndarray[(Kt * b_tile_bytes,), np.dtype[np.uint8]] # 288 KB per MemTile
    b_tile_ty = np.ndarray[(b_tile_bytes,), np.dtype[np.uint8]]      # 8 KB
    c_tile_ty = np.ndarray[(m * n,), np.dtype[np.uint16]]            # 8 KB
    c_col_ty  = np.ndarray[(n_rows * m * n,), np.dtype[np.uint16]]   # 32 KB

    zero_k = Kernel("zero_acc_16x256", "mm_w4a8_16x256_bf16.o", [])
    mac_k  = Kernel("mac_w4a8_16x256x64", "mm_w4a8_16x256_bf16.o", [a_tile_ty, b_tile_ty])
    fin_k  = Kernel("finalize_bf16_16x256", "mm_w4a8_16x256_bf16.o", [c_tile_ty])

    a_fifos = []
    a_bcast = []
    for r in range(n_rows):
        fa = ObjectFifo(a_tile_ty, name=f"inA_r{r}", depth=2)
        fb = fa.cons().forward(name=f"inA_mt_r{r}", depth=2, placement=Tile(r, 1))
        a_fifos.append(fa)
        a_bcast.append(fb)

    b_fifos = []
    b_bcast = []
    c_fifos = []
    workers = []
    for c in range(n_cols):
        fb = ObjectFifo(b_col_ty, name=f"inB_c{c}", depth=1)
        fb_mt = fb.cons().forward(
            obj_type=b_tile_ty,
            name=f"inB_mt_c{c}",
            depth=2,
            placement=Tile(c, 1),
        )
        b_fifos.append(fb)
        b_bcast.append(fb_mt)

        fc = ObjectFifo(c_col_ty, name=f"outC_c{c}", depth=1)
        fc_rows = fc.prod().join(
            offsets=[r * m * n for r in range(n_rows)],
            obj_types=[c_tile_ty] * n_rows,
            depths=[2] * n_rows,
            names=[f"outC_c{c}_r{r}" for r in range(n_rows)],
            placement=Tile(c, 1),
        )
        c_fifos.append(fc)

        for r in range(n_rows):
            def core_fn(fa, fb, fc, zk, mk, fk):
                for _ in range_(Mt):
                    zk()
                    for _ in range_(Kt):
                        ea = fa.acquire(1)
                        eb = fb.acquire(1)
                        mk(ea, eb)
                        fa.release(1)
                        fb.release(1)
                    ec = fc.acquire(1)
                    fk(ec)
                    fc.release(1)
            workers.append(
                Worker(
                    core_fn,
                    fn_args=[a_bcast[r].cons(), b_bcast[c].cons(), fc_rows[r].prod(), zero_k, mac_k, fin_k],
                    placement=Tile(c, r + 2),
                )
            )

    rt = Runtime()
    with rt.sequence(A_ty, B_ty, C_ty) as (A, B, C):
        rt.start(*workers)
        a_blk = Kt * m * k
        b_blk = Kt * b_tile_bytes
        c_blk = n_rows * m * n
        tg = rt.task_group()
        for c in range(n_cols):
            b_tap = TensorAccessPattern(
                tensor_dims=(n_cols * b_blk,),
                offset=c * b_blk,
                sizes=[1, b_blk],
                strides=[1, 1],
            )
            rt.fill(b_fifos[c].prod(), B, tap=b_tap, placement=Tile(c, 0), task_group=tg)
        for r in range(n_rows):
            a_tap = TensorAccessPattern(
                tensor_dims=(M * K,),
                offset=r * Mt * a_blk,
                sizes=[1, Mt * a_blk],
                strides=[1, 1],
            )
            rt.fill(a_fifos[r].prod(), A, tap=a_tap, placement=Tile(r, 0), task_group=tg)
        for c in range(n_cols):
            c_tap = TensorAccessPattern(
                tensor_dims=(M * N,),
                offset=c * Mt * c_blk,
                sizes=[1, Mt * c_blk],
                strides=[1, 1],
            )
            rt.drain(c_fifos[c].cons(), C, tap=c_tap, placement=Tile(c, 0), wait=True, task_group=tg)
        rt.finish_task_group(tg)

    prog = Program(NPU2Col4(), rt)
    return prog.resolve_program(SequentialPlacer())


if __name__ == "__main__":
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    print(build_gemm(M=M, N=1024, K=2304))
