"""S40: facts about PyTorch on Apple GPUs (MPS/Metal), measured on the Mac.

Run with scripts/mac.sh 'python bench/mps_facts.py [GEMMA_FILE]'.
Short output: one line per fact.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

GIB = 1 << 30


def sync():
    torch.mps.synchronize()


def bench_copy():
    """Device-to-device copy of 1 GiB in fp16, average of 10 runs."""
    n = GIB // 2
    src = torch.randn(n, dtype=torch.float16, device="mps")
    dst = torch.empty_like(src)
    sync()
    times = []
    for _ in range(10):
        t0 = time.perf_counter()
        dst.copy_(src)
        sync()
        times.append(time.perf_counter() - t0)
    best = min(times)
    avg = sum(times) / len(times)
    print(f"copy 1 GiB fp16: avg {avg * 1e3:.2f} ms -> {GIB / avg / 1e9:.1f} GB/s "
          f"(best {GIB / best / 1e9:.1f} GB/s; traffic x2 = {2 * GIB / avg / 1e9:.1f} GB/s)")
    del src, dst
    torch.mps.empty_cache()


def bench_read():
    """Pure read of 1 GiB in a Metal kernel: one thread per 1024 half4, partial sums."""
    n = GIB // 2  # fp16 elements
    x = torch.randn(n, dtype=torch.float16, device="mps")
    lib = torch.mps.compile_shader(
        "kernel void read_sum(device const half4* in, device float* out,"
        " constant uint& n4, constant uint& chunk,"
        " uint tid [[thread_position_in_grid]]) {"
        " uint start = tid * chunk;"
        " uint end = start + chunk < n4 ? start + chunk : n4;"
        " float acc = 0.f;"
        " for (uint i = start; i < end; ++i) {"
        " half4 v = in[i];"
        " acc += (float)v.x + (float)v.y + (float)v.z + (float)v.w; }"
        " out[tid] = acc; }")
    n4 = n // 4
    chunk = 1024
    threads = (n4 + chunk - 1) // chunk
    out = torch.zeros(threads, dtype=torch.float32, device="mps")
    sync()
    times = []
    for _ in range(10):
        t0 = time.perf_counter()
        lib.read_sum(x, out, n4, chunk, threads=threads)
        sync()
        times.append(time.perf_counter() - t0)
    avg = sum(times) / len(times)
    print(f"read 1 GiB fp16 (Metal): avg {avg * 1e3:.2f} ms -> {GIB / avg / 1e9:.1f} GB/s")
    del x, out
    torch.mps.empty_cache()


def bench_launch():
    """Launch cost of an empty Metal kernel, with and without per-launch sync."""
    lib = torch.mps.compile_shader(
        "kernel void noop(uint idx [[thread_position_in_grid]]) {}")
    x = torch.zeros(1, device="mps")
    # (a) synchronize after every launch
    lib.noop(x, threads=1)
    sync()
    n = 100
    t0 = time.perf_counter()
    for _ in range(n):
        lib.noop(x, threads=1)
        sync()
    per_a = (time.perf_counter() - t0) / n * 1e6
    # (b) 1000 launches, one synchronize
    sync()
    t0 = time.perf_counter()
    for _ in range(1000):
        lib.noop(x, threads=1)
    sync()
    per_b = (time.perf_counter() - t0) / 1000 * 1e6
    print(f"launch empty kernel: with sync {per_a:.1f} us, batched {per_b:.1f} us")


def bench_bfloat():
    """bfloat in a Metal kernel and torch.matmul in bf16 on MPS."""
    lib = torch.mps.compile_shader(
        "kernel void bf2f(device float* out, device const bfloat* in,"
        " uint idx [[thread_position_in_grid]]) { out[idx] = (float)in[idx]; }")
    xb = torch.tensor([1.0, 2.5, -3.75], dtype=torch.bfloat16, device="mps")
    ob = torch.zeros(3, device="mps")
    try:
        lib.bf2f(ob, xb)
        sync()
        ok = ob.tolist() == [1.0, 2.5, -3.75]
        print(f"bfloat kernel: {'ok' if ok else 'WRONG ' + str(ob.tolist())}")
    except Exception as e:
        print(f"bfloat kernel: ERROR {type(e).__name__}: {e}")
    try:
        a = torch.randn(64, 64, dtype=torch.bfloat16, device="mps")
        b = torch.randn(64, 64, dtype=torch.bfloat16, device="mps")
        c = a @ b
        sync()
        ref = (a.float() @ b.float())
        err = (c.float() - ref).abs().max().item()
        print(f"torch.matmul bf16 [64,64]: ok, max err vs fp32 {err:.4f}")
    except Exception as e:
        print(f"torch.matmul bf16 [64,64]: ERROR {type(e).__name__}: {e}")


def bench_ops():
    """Torch ops the models use, on MPS: ok or the exact error message."""
    def check(name, fn):
        try:
            fn()
            sync()
            print(f"op {name}: ok")
        except Exception as e:
            print(f"op {name}: ERROR {type(e).__name__}: {e}")

    def index_copy_():
        dst = torch.zeros(5, 3, device="mps")
        src = torch.ones(2, 3, device="mps")
        idx = torch.tensor([1, 3], device="mps")
        dst.index_copy_(0, idx, src)

    def scatter_():
        dst = torch.zeros(3, 4, device="mps")
        dst.scatter_(1, torch.tensor([[1], [2]], device="mps"), 1.0)

    def topk():
        x = torch.randn(2, 10, device="mps")
        x.topk(3, dim=-1)

    def argmax():
        torch.randn(2, 10, device="mps").argmax(-1)

    def multinomial():
        g = torch.Generator(device="mps")
        g.manual_seed(0)
        p = torch.rand(10, device="mps")
        p = p / p.sum()
        torch.multinomial(p, 5, replacement=True, generator=g)

    def masked_fill_():
        x = torch.ones(3, 3, device="mps")
        x.masked_fill_(torch.eye(3, dtype=torch.bool, device="mps"), 0.0)

    def matmul_fp32():
        a = torch.randn(1, 3840, device="mps")
        b = torch.randn(3840, 3840, device="mps")
        a @ b

    check("index_copy_", index_copy_)
    check("scatter_", scatter_)
    check("topk", topk)
    check("argmax", argmax)
    check("multinomial(mps generator)", multinomial)
    check("masked_fill_", masked_fill_)
    check("matmul fp32 [1,3840]x[3840,3840]", matmul_fp32)


def bench_load(path):
    """Time to bring every tensor of a GGUF file onto MPS, then free it all."""
    from pynference.gguf import GGUFFile
    f = GGUFFile(path)
    total = sum(t.nbytes for t in f.tensors.values())
    sync()
    t0 = time.perf_counter()
    tensors = {}
    for name, info in f.tensors.items():
        tensors[name] = torch.from_numpy(f.raw(name)).to("mps")
    sync()
    dt = time.perf_counter() - t0
    drv = torch.mps.driver_allocated_memory()
    cur = torch.mps.current_allocated_memory()
    print(f"load {len(f.tensors)} tensors ({total / 1e9:.2f} GB) from {path}: "
          f"{dt:.1f} s -> {total / dt / 1e9:.2f} GB/s")
    print(f"after load: driver_allocated {drv / 1e9:.2f} GB, current_allocated {cur / 1e9:.2f} GB")
    del tensors
    torch.mps.empty_cache()
    f.close()
    print(f"after free: driver_allocated {torch.mps.driver_allocated_memory() / 1e9:.2f} GB")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "/Volumes/Home/gguf/gemma-4-12b-it-UD-Q4_K_XL.gguf"
    print(f"torch {torch.__version__}, mps {torch.backends.mps.is_available()}")
    bench_copy()
    bench_read()
    bench_launch()
    bench_bfloat()
    bench_ops()
    bench_load(path)


if __name__ == "__main__":
    main()