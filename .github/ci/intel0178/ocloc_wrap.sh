#!/bin/sh
# Inside the ubuntu:22.04 build container: run the RUNNER HOST's ocloc (26.35, knows bmg-g31) with the host's own dynamic loader and libraries (bind-mounted at /host-lib, /host-bin).
# The device code it makes does not depend on the container's glibc; only the compiler (oneAPI 2026.1.1) and the packaging stay those of the release container.
exec /host-lib/ld-linux-x86-64.so.2 --library-path /host-lib:/host-local-lib /host-bin/ocloc "$@"
