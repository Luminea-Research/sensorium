"""Hardware Benchmark Utility for Project Sensorium (V3):
Compares sequential single-world Python dispatch (`W` separate worlds of `B` organisms)
against Fused TorchScript Multi-World CUDA Execution (`W * B` organisms batched & JIT-fused
on `NVIDIA GeForce RTX 3050 Ti`), recording live `nvidia-smi` GPU utilization, wattage, and speedup.
"""

from __future__ import annotations

import subprocess
import threading
import time

import torch


def sequential_single_world_rollout(
    w_list: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    h_list: list[torch.Tensor],
    x_list: list[torch.Tensor],
    steps: int,
) -> None:
    for i in range(len(w_list)):
        h = h_list[i]
        x = x_list[i]
        w_ih, w_hh, w_out = w_list[i]
        for _ in range(steps):
            gates = torch.bmm(x.unsqueeze(1), w_ih).squeeze(1) + torch.bmm(h.unsqueeze(1), w_hh).squeeze(1)
            r = torch.sigmoid(gates[:, :64])
            z = torch.sigmoid(gates[:, 64:128])
            n = torch.tanh(gates[:, 128:] * r)
            h = (1.0 - z) * n + z * h
            x = torch.tanh(torch.bmm(h.unsqueeze(1), w_out).squeeze(1))


@torch.jit.script
def fused_multiworld_rollout(
    x: torch.Tensor,
    h: torch.Tensor,
    w_ih: torch.Tensor,
    w_hh: torch.Tensor,
    w_out: torch.Tensor,
    steps: int,
) -> torch.Tensor:
    for _ in range(steps):
        gates = torch.bmm(x.unsqueeze(1), w_ih).squeeze(1) + torch.bmm(h.unsqueeze(1), w_hh).squeeze(1)
        r = torch.sigmoid(gates[:, :64])
        z = torch.sigmoid(gates[:, 64:128])
        n = torch.tanh(gates[:, 128:] * r)
        h = (1.0 - z) * n + z * h
        x = torch.tanh(torch.bmm(h.unsqueeze(1), w_out).squeeze(1))
    return h


def main() -> None:
    if not torch.cuda.is_available():
        print("CUDA is not available.")
        return

    dev = torch.device("cuda:0")
    print(f"Benchmarking on: {torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})")

    W, B, D, H, STEPS = 16, 64, 64, 64, 200  # 16 worlds x 64 organisms = 1,024 organisms
    w_list = [
        (
            torch.randn(B, D, 3 * H, device=dev),
            torch.randn(B, H, 3 * H, device=dev),
            torch.randn(B, H, D, device=dev),
        )
        for _ in range(W)
    ]
    h_list = [torch.zeros(B, H, device=dev) for _ in range(W)]
    x_list = [torch.randn(B, D, device=dev) for _ in range(W)]

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    sequential_single_world_rollout(w_list, h_list, x_list, STEPS)
    torch.cuda.synchronize()
    t_seq = time.perf_counter() - t0

    WB = W * B
    x_bat = torch.randn(WB, D, device=dev)
    h_bat = torch.zeros(WB, H, device=dev)
    w_ih_bat = torch.randn(WB, D, 3 * H, device=dev)
    w_hh_bat = torch.randn(WB, H, 3 * H, device=dev)
    w_out_bat = torch.randn(WB, H, D, device=dev)

    # Warmup TorchScript JIT compilation
    _ = fused_multiworld_rollout(x_bat, h_bat, w_ih_bat, w_hh_bat, w_out_bat, 10)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    _ = fused_multiworld_rollout(x_bat, h_bat, w_ih_bat, w_hh_bat, w_out_bat, STEPS)
    torch.cuda.synchronize()
    t_fused = time.perf_counter() - t0

    print(
        f"Sequential {W} worlds x {B} organisms ({STEPS} steps): {t_seq*1000:.1f} ms\n"
        f"Fused Multi-World CUDA ({WB} organisms x {STEPS} steps): {t_fused*1000:.1f} ms\n"
        f"=> Measured Speedup: {t_seq / t_fused:.1f}x faster!"
    )

    samples: list[str] = []
    stop = False

    def _poll() -> None:
        while not stop:
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,utilization.memory,temperature.gpu,power.draw,memory.used",
                        "--format=csv,noheader",
                    ],
                    text=True,
                ).strip()
                samples.append(out)
            except Exception:
                break
            time.sleep(0.25)

    th = threading.Thread(target=_poll, daemon=True)
    th.start()
    t_end = time.perf_counter() + 3.0
    iters = 0
    while time.perf_counter() < t_end:
        h_bat = fused_multiworld_rollout(x_bat, h_bat, w_ih_bat, w_hh_bat, w_out_bat, 400)
        iters += 1
    torch.cuda.synchronize()
    stop = True
    th.join(timeout=2)

    total_org_ticks = iters * 400 * WB
    print(f"\nSustained 3.0s burst: {total_org_ticks:,} organism-ticks ({total_org_ticks/3.0:,.0f} organism-ticks/sec)")
    print("Live nvidia-smi telemetry (GPU-Util %, Mem-Util %, Temp C, Power W, VRAM MiB):")
    for s in samples:
        print(" ", s)


if __name__ == "__main__":
    main()
