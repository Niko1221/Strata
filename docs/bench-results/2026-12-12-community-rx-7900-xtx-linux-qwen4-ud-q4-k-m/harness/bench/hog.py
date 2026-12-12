"""RAM pressure helper: python -m bench.hog <GB> <floor_GB>. Touches every page of 1 GiB blocks until <GB> are held
or MemAvailable would drop below <floor_GB>, then sleeps until killed (max 15 minutes)."""
import sys
import time

GIB = 1 << 30


def avail_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1e6
    return 0.0


def main():
    target, floor = float(sys.argv[1]), float(sys.argv[2])
    blocks = []
    while len(blocks) < int(target) and avail_gb() - 1.1 > floor:
        b = bytearray(GIB)
        b[::4096] = b"\x01" * len(range(0, GIB, 4096))
        blocks.append(b)
    print(f"holding {len(blocks)} GiB", flush=True)
    time.sleep(900)


if __name__ == "__main__":
    main()
