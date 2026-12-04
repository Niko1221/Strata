# Host environment (added 2026-12-01, after the runs)

Supplementary provenance for this run. The benchmark runner could only see the inside of the Docker
container; these facts were measured on the host that served this engine. All runs in
docs/bench-results/2026-11-30-* used this same host, and the test GPU always sat in the same physical
PCIe slot.

- Host: `rav-5800x3d`, Ubuntu 26.04.1 LTS, kernel 7.0.0-44-generic. (The README above lists
  Ubuntu 24.04.5 LTS: that is the container image's OS, not the host's.)
- Host GPU driver: NVIDIA 580.178.04. The engine is the CUDA 12 build; the README's "cuda 13.0"
  runtime line is the CUDA level reported by the host driver.
- CPU: AMD Ryzen 7 5800X3D, 8 cores / 16 threads, AVX2, no AVX-512, 96 MiB L3.
- RAM: 125.7 GiB (134,983,823,360 bytes). Memory speed not measured.
- Model storage: Samsung SSD 990 PRO 1 TB, NVMe (`nvme0n1`), the drive holding `/data`.
- PCI Express, test GPU slot `0000:09:00.0`, behind AMD Starship/Matisse GPP bridge `0000:00:03.1`:
  - Root port capability (host side): 16 GT/s (PCIe 4.0), width x16.
  - Card capability: depends on the card; the slot negotiated width x16.
  - Measured on 2026-12-01 with a Tesla P40 in the slot: card LnkCap 8 GT/s (PCIe 3.0) x16,
    LnkSta 2.5 GT/s x16 at idle (the link idles at the lowest speed; under load it rises to the
    card's maximum).
  - The link state during the individual runs was not captured; per-card negotiated speed while
    benchmarking is therefore not measured.
- Second GPU: NVIDIA GeForce GT 1030 (2 GB) in `0000:04:00.0`, idle; every run selected only the
  slot-09 card (`GPUS=1` in the container).
- Background: dedicated inference machine; the P40/P100/V100/1080 Ti/1080 cards were swapped by hand
  between sweeps and one model was served at a time.
