# BAR / ReBAR / GTT limits on Linux Thunderbolt eGPUs (RX 9070, Arc Pro B60)

Why: a 16 GiB eGPU behind a 256 MiB aperture still has to place every GPU
allocation through that aperture or through GTT, and the driver rejects
single allocations larger than the per-allocation cap. This note records the
measured limits (2026-12-07, sysfs + `/proc/iomem` reads) and the fix Strata
ships: the allocator adapts, so no host firmware change is required.

## RX 9070 (amdgpu, jw14m2 Linux, TB4)

Device 1002:7550 at `0001:05:00.0`, kernel `7.3.0-6-1-egpu-ARCH`.

| What | Measured |
|---|---|
| VRAM | 17,095,983,104 bytes (15.9 GiB) |
| GTT total | 50,596,036,608 bytes (47.1 GiB, amdgpu auto ≈ 50% RAM) |
| Visible VRAM (BAR aperture) | 268,435,456 bytes = 256 MiB |
| BAR0 range | `c00000000-c0fffffff` (256 MiB, `/proc/iomem`) |
| BAR2 range | `c10000000-c101fffff` (2 MiB) |
| Link | 32.0 GT/s PCIe x16 (enclosure fabric; TB4 tunnel caps real throughput) |
| amdgpu `rebar` | -1 (auto) |
| Resize files | `resource0_resize`, `resource2_resize` present (PCI core BAR resize capable) |

Per-allocation behavior: amdgpu on this stack rejects single large GTT
placements (reported at >512 MiB per allocation) even though the GTT heap has
tens of GiB. The allocator therefore never asks for one huge allocation on
this device: `alloc_device` halves the chunk on rejection down to a 64 MiB
floor and binds the pieces to the one VkBuffer (see `alloc_device` chunk
halving in `src/vk_rt.cpp`).

## Arc Pro B60 (xe, jw16 Linux, TB4)

Device 8086:E211 at `0001:05:00.0`, kernel `7.3.0-2-20261110.1-lab-ARCH`.

| What | Measured |
|---|---|
| BAR0 range | `c00000000-c0fffffff` (256 MiB) |
| BAR1 range | `c10000000-c10ffffff` (16 MiB) |
| BAR2 range | `e03c00000-e03dfffff` (2 MiB) |
| Resize files | `resource2_resize` present |
| Link at idle | 2.5 GT/s x1 (parked; retrains on use) |

With ReBAR off, xe maps only a small CPU-visible window of the 24 GiB lmem;
host-visible allocations cap around 256-300 MiB (seen downstream as the
splash #1 ~300 MiB host-visible allocation cap). The `wrap()` staged path in
`src/vk_rt.cpp` already chunks host-visible staging below the cap.

## Can sysfs BAR resize unlock a bigger BAR?

The resize files exist on both hosts, but enlarging fails on Apple Silicon
TB4 hosts regardless:

1. The aperture sits inside a firmware-fixed MMIO window carved for the
   Thunderbolt tunnel. `resourceN_resize` only re-programs the BAR within
   the space the host bridge already decodes; it cannot grow the window.
2. Apple platform firmware never enables ReBAR on the USB4/TB4 root ports,
   and there is no BIOS setting to change it.
3. A successful resize would also require re-binding the driver and a
   tunnel retrain, neither of which restores a larger decode window on this
   fabric.

On x86 hosts with ReBAR firmware, `echo 1 > resource0_resize` can raise the
aperture, but the allocator still has to work on ReBAR-off enclosures, which
is the common eGPU case.

## Conclusion

Chunked allocation is the clean universal fix: `alloc_device` halves to a
64 MiB floor on rejection (this PR), and `wrap()` stages host memory in
bounded chunks. Both keep working unchanged when a bigger aperture or GTT
cap shows up on some other host.

## RADV GFX1201 import is broken (measured 2026-12-07)

A standalone probe on the RX 9070 (RADV, kernel 7.3.0-6-1-egpu-ARCH) shows:

- Plain GTT HOST_VISIBLE allocations succeed at 64/128/256/384/512/528 MiB
  in a clean process, with 16 GiB of VRAM deliberately held allocated.
- `VK_EXT_external_memory_host` import reports IMPORTABLE in the
  capability query, then fails `VK_ERROR_INVALID_EXTERNAL_HANDLE` at every
  size (64 MiB up to 512 MiB) with correct 4 KiB alignment.

Consequence: any fallback that needs host-pointer import never runs on this
stack, and a process that oversubscribes VRAM can fail even plain GTT
allocations that a clean process makes. The engine must keep VRAM
under-subscribed (a weights-streaming watermark) and must not rely on the
import fallback; the chunk-halving paths in `alloc_device` and `alloc()`
carry the load instead.
