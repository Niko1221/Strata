{ pkgs
, newPkgs
, stratum
, llamaCpu
, llamaVulkan
, rocm
}:

let
  python = import ./python.nix { inherit newPkgs; };
  py = "${python.runtime}/bin/python3";

  # The repository's own checks (tools/check): the engine's CPU build, the Python tests, the docs checks.
  #   nix run .#test                 every step
  #   nix run .#test -- --only py-tools   one step
  testPkg = pkgs.writeShellApplication {
    name = "strata-test";
    runtimeInputs = [ python.test pkgs.cmake pkgs.ninja newPkgs.nodejs_24 pkgs.jq ];
    text = ''
      repo="''${STRATA_REPO:-$(git rev-parse --show-toplevel 2>/dev/null || pwd)}"
      cd "$repo" || exit 1
      exec ${python.test}/bin/python3 tools/check "$@"
    '';
  };

  # The benchmark: Strata against llama.cpp (CPU) and llama.cpp (Vulkan), one model file, one workload.
  # Every engine comes from the store: the engine the package serves, the package's run config (with the
  # placement this machine gets) and the two llama.cpp servers the flake builds.  Every engine reads the
  # same model file, with the same context, the same prompt text and the same sampler, one request at a
  # time.  The run's files go outside docs/ (they hold the paths and the logs of this machine).
  #
  # The cells run in phases, the way the protocol asks for: the short questions three times (the decode
  # comparison), the 4k prompt once and the 16k prompt once (a long prompt takes llama.cpp's CPU backend
  # over two hours on a small card).  The 16k cell gets its own silence limit (STRATA_BENCH_LONG_TIMEOUT,
  # three hours): the server says nothing while it reads the prompt, and the CPU arm needs over two hours
  # to say its first token.
  benchPkg = pkgs.writeShellApplication {
    name = "strata-bench";
    runtimeInputs = [ python.runtime ];
    text = ''
      repo="''${STRATA_REPO:-$(git rev-parse --show-toplevel 2>/dev/null || pwd)}"
      machine="''${STRATA_MACHINE:-$repo/tools/bench/machine-rx570.json}"
      out="''${STRATA_BENCH_OUT:-$repo/bench-results/inkling-vs-llamacpp}"
      shortRounds="''${STRATA_BENCH_SHORT_ROUNDS:-3}"
      longRounds="''${STRATA_BENCH_LONG_ROUNDS:-1}"
      timeout="''${STRATA_BENCH_TIMEOUT:-3600}"
      longTimeout="''${STRATA_BENCH_LONG_TIMEOUT:-10800}"

      mkdir -p "$out"
      config="$out/strata.json"

      # The package's run config (the engine, the model and the tokenizer from the store), with the
      # placement this machine gets and the state folder in the run's own folder.
      "${py}" "${stratum}/share/strata/plan_placement.py" \
        "${stratum}/share/strata/terminal" "${stratum}/share/strata/strata.json" "$config" "$out"

      # The machine file of the repository, with this flake's engine, model, servers and Python in place
      # of the commands it names: the settings stay the machine file's, the binaries are the store's.
      "${py}" - "$machine" "$out/machine.json" "$config" "${py}" \
        "${llamaCpu}/bin/llama-server" "${llamaVulkan}/bin/llama-server" \
        "${stratum}/share/strata/terminal/serve" <<'PYTHON'
      import json
      import sys

      source, target, config, python, cpu, vulkan, serve = sys.argv[1:8]
      with open(source, encoding="utf-8") as stream:
          machine = json.load(stream)
      with open(config, encoding="utf-8") as stream:
          run_config = json.load(stream)
      args = [str(arg) for arg in (run_config.get("args") or [])]
      machine["strata_cfg"] = config
      machine["serve"] = serve
      machine["python"] = python
      machine["llama_server"] = {"cpu": cpu, "vulkan": vulkan}
      machine["gguf"] = args[args.index("--native") + 1] if "--native" in args else ""
      with open(target, "w", encoding="utf-8") as stream:
          json.dump(machine, stream, indent=1)
      PYTHON

      harness="$repo/tools/bench/bench_inkling_vs_llama.py"
      echo "The run's files go to $out"

      "${py}" "$harness" run --machine "$out/machine.json" --out "$out" \
        --rounds "$shortRounds" --cells short --timeout "$timeout"
      "${py}" "$harness" run --machine "$out/machine.json" --out "$out" \
        --rounds "$longRounds" --start-round "$shortRounds" --cells 4k --timeout "$timeout"
      "${py}" "$harness" run --machine "$out/machine.json" --out "$out" \
        --rounds "$longRounds" --start-round "$((shortRounds + longRounds))" --cells 16k --timeout "$longTimeout"

      "${py}" "$harness" summary --out "$out"
      "${py}" "$harness" quality --machine "$out/machine.json" --out "$out"

      # llama.cpp's own placement: one verbose load of the Vulkan backend, so the report can show how it
      # put the model (its own lines, in fit.log).  The load is the one the Vulkan arm makes, with the
      # verbosity turned up; it is stopped as soon as the model is loaded.
      mapfile -t fitSettings < <("${py}" - "$out/machine.json" "$config" <<'PYTHON'
      import json
      import sys
      machine = json.load(open(sys.argv[1], encoding="utf-8"))
      args = [str(arg) for arg in (json.load(open(sys.argv[2], encoding="utf-8")).get("args") or [])]
      model = args[args.index("--native") + 1] if "--native" in args else ""
      print(machine.get("context", 32768))
      print(machine.get("threads", 12))
      print(model)
      PYTHON
      )
      context="''${fitSettings[0]:-32768}"
      threads="''${fitSettings[1]:-12}"
      model="''${fitSettings[2]:-}"
      if [ -n "$model" ]; then
        "${llamaVulkan}/bin/llama-server" -m "$model" --host 127.0.0.1 --port 8199 \
          -c "$context" -t "$threads" -np 1 --no-webui --jinja -fa auto --special -lv 5 \
          > "$out/fit.log.raw" 2>&1 &
        serverPid=$!
        for _ in $(seq 1 120); do
          if grep -q "model loaded" "$out/fit.log.raw" 2>/dev/null; then break; fi
          sleep 5
        done
        kill "$serverPid" 2>/dev/null || true
        wait "$serverPid" 2>/dev/null || true
        grep -E "common_fit_a|fit_impl|load_tensors: offloaded|model buffer size|llama_kv_cache: size =|compute buffer size|memory breakdown" \
          "$out/fit.log.raw" > "$out/fit.log" || true
        rm -f "$out/fit.log.raw"
        # an empty log is no evidence: the report only links to it when the load said something
        [ -s "$out/fit.log" ] || rm -f "$out/fit.log"
      fi

      echo "The report: nix run .#bench-report"
    '';
  };

  # The report: the run's numbers as a page in docs/bench-results/, with nothing that names the machine,
  # the user or the network, and the index of that folder rebuilt.
  reportPkg = pkgs.writeShellApplication {
    name = "strata-bench-report";
    runtimeInputs = [ python.runtime ];
    text = ''
      repo="''${STRATA_REPO:-$(git rev-parse --show-toplevel 2>/dev/null || pwd)}"
      run="''${STRATA_BENCH_OUT:-$repo/bench-results/inkling-vs-llamacpp}"
      exec "${py}" "$repo/tools/bench/report_inkling_vs_llama.py" --run "$run" --out "$repo/docs/bench-results" "$@"
    '';
  };

  # The setup, in the development shell: the engine from source for the card, the model, the run config.
  setupPkg = pkgs.writeShellApplication {
    name = "strata-setup";
    runtimeInputs = [
      pkgs.python3
      pkgs.uv
      pkgs.cmake
      pkgs.ninja
      pkgs.pkg-config
      pkgs.gcc
      pkgs.gnumake
      pkgs.git
      rocm
    ];
    runtimeEnv = {
      ROCM_PATH = "${rocm}";
      HIP_PATH = "${rocm}";
    };
    text = ''
      repo="''${STRATA_REPO:-$(git rev-parse --show-toplevel 2>/dev/null || pwd)}"
      cd "$repo" || exit 1
      exec "$repo/setup.sh" "$@"
    '';
  };

in
{
  test = {
    type = "app";
    program = "${testPkg}/bin/strata-test";
    meta.description = "The repository's own checks (the engine's CPU build, the Python tests, the docs checks)";
  };

  bench = {
    type = "app";
    program = "${benchPkg}/bin/strata-bench";
    meta.description = "The comparison: Strata against llama.cpp (CPU) and llama.cpp (Vulkan), one model file, one workload";
  };

  bench-report = {
    type = "app";
    program = "${reportPkg}/bin/strata-bench-report";
    meta.description = "The benchmark's numbers as a page in docs/bench-results/, with the machine's names left out";
  };

  setup = {
    type = "app";
    program = "${setupPkg}/bin/strata-setup";
    meta.description = "The setup: the engine from source for the card, the model and the run config";
  };
}
