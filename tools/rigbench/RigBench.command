#!/bin/bash
# macOS: double-click to open RigBench in the browser. Needs Python 3.9+ (python3 comes with the Xcode tools).
cd "$(dirname "$0")" || exit 1
exec python3 -m rigbench ui
