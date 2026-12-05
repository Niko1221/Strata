#!/usr/bin/env bash
# The packaged Strata: the Terminal, the engine and the model, all from the Nix store.
#
#   strata                     start the server with the pinned model (127.0.0.1:8080)
#   strata serve --config ...  any other command of the Terminal, as it is
#
# The run config lives in the store, so it is copied into the state folder first: the engine's log and its
# working folder have to be writable, and the store is not.  The copy also carries the placement the
# Terminal's plan makes for this machine (how much of the model goes to the card, how much to the RAM).
set -euo pipefail

here="$(dirname "$(readlink -f "$0")")"
share="$here/../share/strata"
state="${XDG_STATE_HOME:-$HOME/.local/state}/strata/nix"
mkdir -p "$state"
config="$state/strata.json"

"$here/python" "$share/plan_placement.py" "$share/terminal" "$share/strata.json" "$config" "$state"

if [ "$#" -eq 0 ]; then
  set -- serve --config "$config"
fi

exec "$here/python" "$share/terminal/strata.py" "$@"
