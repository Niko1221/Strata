# Cloning the file instead of rebuilding it — measured here

Strata's delta path currently writes a complete new file into `<name>.delta.part` (2.8 GB fetched plus
~89 GB copied out of the old file), then hashes it, then replaces the original. On a copy-on-write
filesystem the copy step is unnecessary: clone the old file with `FICLONE`, write only the fetched bytes,
verify, `os.replace`.

## The ioctl number is a trap

Python has no `os.reflink` and no `os.FICLONE` (checked on this box: `python 3.14.10`, both absent).
`fcntl.ioctl(dst_fd, FICLONE, src_fd)` works, but the request code has to be the one coreutils uses:

| number | what it is | result on btrfs | result on ZFS |
| --- | --- | --- | --- |
| `0x9409` = `_IO(0x94, 9)` | the `_IO()` form some headers define | `ENOTTY` | `ENOTTY` |
| `0x40049409` = `_IOW(0x94, 9, int)` | what coreutils `copy.c:82` defines and calls | succeeds | succeeds |

`strace -e raw=ioctl` on `cp --reflink=always` shows `ioctl(0x4, 0x40049409, 0x3) = 0`; the same call with
`0x9409` in my own C binary and in Python returned `ENOTTY`. Anyone implementing this must use the `_IOW`
number, or call out to `cp --reflink=always` (which also proves support, because `always` refuses to fall
back). Coreutils source is in `/home/aaron/checkouts/coreutils`, the call is `copy.c` `ficlone()`.

## Cloning is free; patching a clone is where the two filesystems differ

Each trial writes 512 MiB–1 GiB of `/dev/urandom` data, clones it with `FICLONE`, `sync`es, and measures
the `df --output=avail` delta. btrfs is `/mnt/nvme` (`compress-force=zstd:1`), ZFS is
`~/models-slow-ssd` (zfs-2.4.5, `compression=on`, `recordsize` default).

| | write the source | clone it | overwrite 80 MiB of the clone |
| --- | --- | --- | --- |
| btrfs | 1.00 GiB | **0.000 GiB** | **0.078 GiB** (what was written) |
| ZFS | 0.99 GiB | **0.010 GiB** | 0.0 MiB in one trial, **512.4 MiB** in the next |

btrfs remaps exactly the blocks you write. ZFS's block-reference-table remap was not predictable in three
trials: one remapped nothing, one remapped the whole file, and the 92 GB gyro patch below reported
+91.94 GB allocated for a 2.89 GB patch. On ZFS assume worst case = the whole file; the saving there is
time, not space.

## The gyro v1 → v2 patch through a clone (91,965,774,272 B, TQ2_0)

`/mnt/zfsserver/aaron/modeltesting/gyro_reflink.py`, on the ZFS dataset. The fetched runs are taken from
the local NVMe copy of v2 rather than the network, so this isolates the local cost of the design; the
2,893,021,184 B in 372 runs is the same set the live-URL update fetched.

| step | time | dataset `used` |
| --- | --- | --- |
| `FICLONE` clone of 91.97 GB | 4.12 s | +0.0 MB |
| `pwrite` the 372 fetched runs, 2.89 GB | 24.2 s (120 MB/s) | +91.94 GB |
| whole-file SHA-256 of the patched clone | 192.2 s (479 MB/s) | — |
| result | | `sha256 4791f759c7fbbf4742e8c07249583233d038415d9964f70d4ff476990842e770` — matches the pinned v2 |

For comparison, `setup.download()` with the same manifest on the same hardware took 1241.8 s, because it
writes 92 GB of assembled output (~140 MB/s for a ZFS write here) before it can hash anything. The clone
path reaches the same verified result in ~220 s.

## Two limits that decide where it can be used

- **Only when the offsets do not move.** In-place `pwrite` at the destination offset is valid exactly when
  the plan's copy runs have `src == dst` — a same-size edit. A metadata change that grows the header shifts
  every payload byte, and then the payload has to be written somewhere else anyway, so that class stays on
  the assemble path. The gyro case (identical tensor table, identical length) is the in-place class; the
  gemma chat-template case (header grew) is not.
- **Filesystems without cloning get today's behaviour.** `FSCTL_DUPLICATE_EXTENTS_TO_FILE` is ReFS-only —
  NTFS has no block cloning — and ext4 does not implement `FICLONE`. APFS clones by default on `cp`. So the
  clone is an optimization with a fallback, not a requirement.
