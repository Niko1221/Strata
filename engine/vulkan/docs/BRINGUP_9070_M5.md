# Strata Inkling-2-Mini Vulkan bring-up — RX 9070 (jw14m2) and M5 Max

Source of truth for the matched-run collection after the 5060 Ti leg.
Verified baseline: jw16 (Apple M1 Max via Borealis + Arc B60 via ANV),
commit c353857c on `w9d-vulkan-scaffold`.

## A. jw14m2 RX 9070 — zero-local-disk NFS streaming recipe

Constraint: jw14m2's local disk has a 16 GiB floor that must not be
consumed. The model alone is 13.36 GiB. Everything lands on NFS; the only
local installs are the Vulkan loader/driver packages (a few MB).

### A.1 NFS exports (server = jw16, Arch aarch64)

```sh
sudo pacman -S nfs-utils
# /etc/exports:
#   /home/joshuawarren/.strata                 100.74.23.64(ro,no_subtree_check,async)
#   /home/joshuawarren/scratch/strata-vulkan   100.74.23.64(ro,no_subtree_check,async)
sudo systemctl enable --now nfs-server
sudo exportfs -ra
```

Any host with the file works as the server — jw16 has a known-good copy at
`~/.strata/Inkling-2-Mini-SQ-15.strata`. aarch64 serving x86_64 is fine;
NFS is byte-level.

### A.2 jw14m2 client setup

```sh
sudo pacman -S nfs-utils vulkan-icd-loader vulkan-radeon libgomp   # radv + loader only
sudo mkdir -p /mnt/strata-model /mnt/strata-src
sudo mount -t nfs -o ro,nfsvers=4.2,soft,timeo=50 jw16mbp1-linux:/home/joshuawarren/.strata /mnt/strata-model
sudo mount -t nfs -o ro,nfsvers=4.2,soft,timeo=50 jw16mbp1-linux:/home/joshuawarren/scratch/strata-vulkan /mnt/strata-src
```

### A.3 Binary — two paths, pick by what jw14m2 runs

- **Fast path**: ship the prebuilt x86_64 binary. Its only dynamic deps are
  `libvulkan.so.1` + `libgomp` (shaderc is statically linked). Copy
  `engine/src/inkling2/build-vk/strata-inkling` from the x86 build onto the
  NFS export; run it in place. Zero local disk consumed.
- **Fallback**: build on jw14m2 with source AND build dir both on the NFS
  mount (`cmake -S /mnt/strata-src/engine/src/inkling2 -B /mnt/build-vk` on
  a writable export). Slower over the wire, still zero local disk.

### A.4 Run

```sh
STRATA_VK_DEVICE=<radv index from vulkaninfo --summary> \
INK_VK_SHADER_DIR=/mnt/strata-src/engine/vulkan/shaders/inkling2 \
/mnt/strata-src/engine/src/inkling2/build-vk/strata-inkling \
    --selfcheck   # must pass first
/mnt/strata-src/engine/src/inkling2/build-vk/strata-inkling \
    --bench --draft off --native /mnt/strata-model/Inkling-2-Mini-SQ-15.strata
```

`--draft on` for the spec leg. Env vars: `STRATA_VK_DEVICE` selects by
`vulkaninfo` enumeration index (RADV, not llvmpipe); `STRATA_VK_MATH=fast`
and `STRATA_VK_F16=1` exist if tuning is wanted.

### A.5 Why this satisfies the disk floor

- The loader `mmap`s the `.strata` file read-only; over NFS the page cache
  streams pages on demand — no local copy is ever made.
- `wrap()` then stages weights into DEVICE_LOCAL VRAM in ≤512 MiB chunks
  (w7T, c353857c). If RADV's host-import probe succeeds it imports the
  mmap'd pages instead — also zero disk.
- Shader cache: point `MESA_SHADER_CACHE_DIR=/mnt/strata-src/.mesa-cache`
  if even cache writes must stay off local disk.

### A.6 RX 9070 expectations / traps

- RADV needs Mesa ≥ 25.x for RDNA4 (gfx1201); check `vulkaninfo` shows the
  9070 before anything else.
- 16 GiB VRAM ≈ B60's usable heap0 (~15.4–16.0 GiB). Weights+runtime
  ≈15.4 GiB leaves ~0.5 GiB — KV (~4.3 GiB at ctx131072) will NOT fit;
  expect `alloc_device → sysmem mirror` lines at init (that's w7T's
  graceful fallback, GPU reads through the sysmem window — slower but
  correct). For clean numbers use `--ctx 2048` or `--kv-dtype fp8` to
  shrink KV into VRAM.
- No GPU lock needed — jw14m2 is single-tenant for now.

## B. M5 Max — Strata Linux Vulkan bring-up checklist

M5 Max is the same stack as jw16's M1 leg: `vulkan-aurora` (Borealis) on
Omarchy/Arch-ARM. The checklist assumes the box already boots Linux.

1. **Driver gate** — `vulkaninfo --summary` must list an Apple device with
   `driverName = Borealis`. If absent: STOP — that's platform bring-up
   (kernel dtb/firmware + mesa-aurora G-family support), not this list.
   Check `pacman -Qs mesa-aurora` and `ls /usr/share/vulkan/icd.d/asahi*`.
2. **Packages** — `sudo pacman -S vulkan-icd-loader vulkan-aurora glslang
   shaderc cmake gcc`. shaderc optional (all .spv are committed; runtime
   compile is only a fallback).
3. **Tree** — rsync `engine/` from `w9d-vulkan-scaffold` @ c353857c or
   clone the branch. ~84 MiB.
4. **Build** — `cmake -S engine/src/inkling2 -B build-vk
   -DCMAKE_BUILD_TYPE=Release && cmake --build build-vk
   --target strata-inkling -j$(nproc)`. If the link fails on
   `shaderc_combined` unresolveds, install shared `shaderc` +
   `spirv-tools` — the CMake prefers `shaderc_shared` when present.
5. **Model** — copy `Inkling-2-Mini-SQ-15.strata` (13.36 GiB) locally
   (UMA box, disk is cheap; Borealis lacks `VK_EXT_external_memory_host`
   so loading is always staged — a load-time-only cost).
6. **Env** — `INK_VK_SHADER_DIR=<tree>/engine/vulkan/shaders/inkling2`;
   `STRATA_VK_DEVICE=<index>` if more than one GPU enumerates.
7. **Lock** — `flock -w 300 /tmp/m1-gpu.lock` (lab convention; pick the
   box's own lock path if it has other GPU tenants).
8. **Verify, in order** — `--selfcheck` → `--bench` (plain) →
   `--bench --draft on` → `--kld-eval` vs a CPU `--dump-ref`
   (expect KLD ≤ 0.002, Top-1 100%) → `--spec-check 32 --prompt-ids <ids>`
   (expect "speculative vs plain: identical").
9. **Traps** —
   - `wrap(): host-import unavailable ... staging via alloc` is NORMAL on
     Borealis, not an error.
   - Kernels hardcode subgroupSize 32; we pin `requiredSubgroupSize`
     where the device offers it. M1 was 32; verify M5's subgroup props —
     if Borealis-on-M5 doesn't expose `VK_EXT_subgroup_size_control` AND
     subgroupSize≠32, kernels silently miscompute (llvmpipe lesson).
   - jw16 hard-rebooted twice under GPU load — run under the lock, expect
     possible panics during first runs.
   - `allocated`/`workSet` assumes UMA — fine on M5 Max.
10. **Collect for the article** — plain `--bench` (tps + ppts),
    `--bench --draft on` (delta vs plain), parallel slots if wanted
    (`--parallel 4`), ctx 512/2048 rows, record Mesa + kernel versions.
