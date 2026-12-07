{
  description = "Strata - run powerful LLM models on ordinary PCs: a reproducible Nix package (the Terminal, the engine and the model in one store), a development shell with the ROCm toolchain a source build needs, the llama.cpp builds the comparison uses, and the commands that run the checks and the benchmarks";

  inputs = {
    # 24.11 is the last nixpkgs with the ROCm 5.7 packages: ROCm 5.7 is the last ROCm with code for gfx803
    # (the RX 570 / 580 / 590), so a card like that is compiled from source against it (docs/AMD_HIP.md).
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-24.11";
    # llama.cpp, the other engine in the comparison (tools/bench/bench_inkling_vs_llama.py).  The tag is the
    # release that has the Inkling-2-Mini architectures (inkling2, inkling2_loop) and the Vulkan backend.
    llamacpp.url = "github:ggml-org/llama.cpp/b12939";
    # The llama.cpp builds need a newer glibc than 24.11 has: the machine's own Vulkan driver (Mesa's RADV)
    # needs GLIBC_ABI_GNU2_TLS, which glibc 2.42 introduced, and that driver is what gives the Vulkan arm a
    # device at all.  This nixpkgs (glibc 2.44) is pinned to the revision the llama.cpp input uses.  The engine
    # build stays on 24.11, which is the last nixpkgs with the ROCm 5.7 packages.  The Python packages come
    # from this set too: the same ones terminal/requirements.txt pins (with the patch releases that set has:
    # numpy 2.5.4, regex 2026.9.29 and tqdm 4.70.0 are one step newer than the pins).
    llamacppNixpkgs.url = "github:NixOS/nixpkgs/c555305170f8bdcc9d420912c04cdf3d6d61d08c";
    # The model Strata serves.  One file, pinned by its hash in flake.lock: the same bytes on every machine.
    # Another file: nix build .#strata --override-input model /path/to/other.gguf
    model = {
      url = "https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/357051619a8805c032e58a9976cea9bddb0832cd/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf";
      flake = false;
    };
    # The card's picture reader (the Vision shard), pinned like the setup downloads it.
    vision = {
      url = "https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/resolve/5623ceb47d7a01db827460ce1c23e7818a75661b/Inkling-2-Mini-Vision-v2.strata";
      flake = false;
    };
  };

  outputs = { nixpkgs, llamacpp, llamacppNixpkgs, model, vision, self, ... }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" ];
      # The AMD engine (the ROCm 5.7 toolchain) is x86_64 only: a card like the RX 570 runs there.
      amdSystems = [ "x86_64-linux" ];

      pkgsFor = system:
        import nixpkgs {
          inherit system;
          config.allowUnfree = true;
        };

      # The newer set (glibc 2.44): the llama.cpp builds (the machine's Vulkan driver needs it) and the
      # Python packages (the ones terminal/requirements.txt pins).
      newPkgsFor = system:
        import llamacppNixpkgs {
          inherit system;
          config.allowUnfree = true;
        };

      # The ROCm 5.7 install as one folder: the HIP headers and runtime (clr), hipBLAS, rocBLAS, the device
      # libraries (amdgcn/bitcode), comgr, the HSA runtime and rocminfo.  AMD's /opt/rocm has the same shape, so
      # the engine's build needs nothing else to compile for gfx803.
      rocmRoot = pkgs:
        pkgs.symlinkJoin {
          name = "rocm-5.7";
          paths = with pkgs.rocmPackages_5; [
            clr
            hipblas
            rocblas
            rocm-device-libs
            rocm-comgr
            rocm-runtime
            rocminfo
          ];
        };

      # llama.cpp, built from the pinned source.  `vulkan` turns on the Vulkan backend (the shaders are compiled
      # with glslc, the loader and the headers come from the flake, the driver is the machine's own).
      llamaCpp = pkgs: { vulkan }:
        pkgs.stdenv.mkDerivation {
          pname = "llama.cpp";
          version = "b12939";
          src = llamacpp;
          nativeBuildInputs = [
            pkgs.cmake
            pkgs.ninja
            pkgs.pkg-config
          ]
          ++ pkgs.lib.optionals vulkan [ pkgs.shaderc ];    # glslc: the Vulkan shaders' compiler
          buildInputs = pkgs.lib.optionals vulkan [
            pkgs.vulkan-headers
            pkgs.vulkan-loader
            pkgs.spirv-headers
          ];
          cmakeFlags = [
            "-DCMAKE_BUILD_TYPE=Release"
            "-DLLAMA_BUILD_NUMBER=12939"
            "-DLLAMA_BUILD_TESTS=OFF"
            "-DLLAMA_BUILD_EXAMPLES=OFF"
            "-DLLAMA_BUILD_COMMON=ON"
            "-DLLAMA_BUILD_SERVER=ON"
            "-DLLAMA_BUILD_TOOLS=ON"
            "-DLLAMA_CURL=OFF"
            "-DGGML_NATIVE=ON"
          ]
          ++ pkgs.lib.optionals vulkan [
            "-DGGML_VULKAN=ON"
            "-DCMAKE_PREFIX_PATH=${pkgs.vulkan-headers}:${pkgs.vulkan-loader}:${pkgs.spirv-headers}"
          ];
          doCheck = false;
          meta = {
            description = "llama.cpp, the reference engine (the comparison's second and third arm)";
            homepage = "https://github.com/ggml-org/llama.cpp";
            license = pkgs.lib.licenses.mit;
            platforms = pkgs.lib.platforms.unix;
          };
        };

      # The model file an input names.  An input is one file, but an override may be a folder that holds
      # one; both are the same model file for the run config.  The store calls a single-file input
      # "source", so the file's name is taken from the address the lock keeps.
      lock = builtins.fromJSON (builtins.readFile ./flake.lock);
      inputName = node:
        let
          url = lock.nodes.${node}.locked.url or "";
          matched = builtins.match ".*/([^/]+)" url;
        in
        if matched == null then "model" else builtins.head matched;
      inputFile = input: name:
        if builtins.readFileType input != "directory" then { path = input; name = name; }
        else
          let
            names = builtins.attrNames (builtins.readDir input);
            files = builtins.filter (one: builtins.readFileType (input + "/" + one) == "regular") names;
          in
          if builtins.length files == 1 then { path = input + "/" + (builtins.head files); name = builtins.head files; }
          else throw "the model input must name one file, found ${builtins.length files}";
    in
    {
      devShells = nixpkgs.lib.genAttrs systems (system:
        let
          pkgs = pkgsFor system;
          newPkgs = newPkgsFor system;
          amd = nixpkgs.lib.elem system amdSystems;
          # The ROCm 5.7 the AMD engine is compiled against (ROCM_PATH: the folder setup.py looks at).  Only
          # the systems with an AMD card have it: the ROCm packages of 24.11 are marked broken elsewhere.
          rocm = nixpkgs.lib.optionalString amd "${rocmRoot pkgs}";
          # The Python the shell runs: one interpreter with the Terminal's runtime packages and the checks'
          # packages in it (terminal/requirements.txt and terminal/requirements-dev.txt), so a server the
          # checks start with the same interpreter finds jinja2 and the rest.
          python = import ./nix/python.nix { inherit newPkgs; };
          shell = pkgs.mkShell {
            name = "strata-dev";

            packages = with pkgs; [
              # Build tools (the engine's CMake build).
              git
              gcc
              gnumake
              cmake
              ninja
              pkg-config
              # The comparison's harness (tools/bench/bench_inkling_vs_llama.py) and the Vulkan build.
              vulkan-headers
              vulkan-loader
              spirv-headers
              shaderc                       # glslc: llama.cpp's Vulkan shaders
              vulkan-tools                  # vulkaninfo: the driver's own report
              mesa                          # the software Vulkan driver (lavapipe), a fallback for a headless check
              # The small tools the docs step uses.
              jq
              curl
            ];
               # The Python the setup makes its own environment with (terminal/.venv), and the pinned
               # packages the checks and the benchmark harness run on (no pip, no download), plus the
               # Node the app's own checks want.  They come from the newer nixpkgs together: a package of
               # one set does not load on the interpreter of the other.  They are on the PATH and not in
               # the shell's own build inputs: their glibc (2.44) would then be on the linker's path and
               # the engine's CPU build (24.11's compiler, glibc 2.40) would mix the two.

            # The ROCm 5.7 the AMD engine is compiled against (ROCM_PATH: the folder setup.py looks at).
            ROCM_PATH = rocm;
            HIP_PATH = rocm;

            shellHook = ''
              # The ROCm the engine's build links against: the folder setup.py's hip_probe() looks at.
              ${nixpkgs.lib.optionalString amd "export ROCM_PATH=${rocmRoot pkgs}"}
              ${nixpkgs.lib.optionalString amd "export HIP_PATH=${rocmRoot pkgs}"}
              ${nixpkgs.lib.optionalString amd "export PATH=$ROCM_PATH/bin:$PATH"}
              # The Python the checks and the benchmark harness use (the pinned packages, no venv needed),
              # and the Node the app's checks use.
              export PATH=${python.test}/bin:${newPkgs.nodejs_24}/bin:${newPkgs.uv}/bin:$PATH
              export STRATA_NIX_PYTHON=${python.test}/bin/python
              # An inherited LD_LIBRARY_PATH can bring another glibc's compiler runtime into the shell:
              # the engine's CPU build (this shell's gcc, glibc 2.40) would then load a newer libstdc++
              # and its tests would stop with "GLIBC_ABI_DT_X86_64_PLT not found".  The compiler runtimes
              # are dropped from it: every program in the shell finds its own through its RPATH.
              if [ -n "''${LD_LIBRARY_PATH:-}" ]; then
                export LD_LIBRARY_PATH=$(printf '%s' "$LD_LIBRARY_PATH" | tr ':' '\n' | grep -v -- '-gcc-[0-9][0-9.]*-lib/lib$' | paste -sd: -)
              fi
            '';
          };
        in
        {
          default = shell;
          strata = shell;
        });

      # The packages of every system.  The llama.cpp builds are everywhere; the ROCm toolchain and the AMD
      # engine are only on the systems AMD's cards run on (x86_64).
      packages = nixpkgs.lib.genAttrs systems (system:
        let
          pkgs = pkgsFor system;
          # The llama.cpp builds come from the newer nixpkgs (the newer glibc the machine's Vulkan
          # driver needs); the ROCm 5.7 the engine is compiled against stays on 24.11.
          newPkgs = newPkgsFor system;
          amd = nixpkgs.lib.elem system amdSystems;
        in
        {
          # llama.cpp, the engine the comparison's other two arms use.
          llama-cpu = llamaCpp newPkgs { vulkan = false; };
          llama-vulkan = llamaCpp newPkgs { vulkan = true; };
        }
        // nixpkgs.lib.optionalAttrs amd (
          let
            rocm = rocmRoot pkgs;
            python = import ./nix/python.nix { inherit newPkgs; };
            engine = import ./nix/engine.nix {
              inherit pkgs;
              lib = pkgs.lib;
              rocm = rocm;
              rocmClang = pkgs.rocmPackages_5.llvm.clang;
              rocmBitcode = "${rocm}/amdgcn/bitcode";
              archs = [ "gfx803" ];
            };
            terminalSrc = import ./nix/terminal-source.nix { lib = pkgs.lib; };
            modelInput = inputFile model (inputName "model");
            visionInput = inputFile vision (inputName "vision");
            tokenizer = import ./nix/tokenizer.nix {
              inherit pkgs python engine;
              model = modelInput.path;
            };
            strata = import ./nix/strata.nix {
              inherit pkgs python engine tokenizer terminalSrc;
              model = modelInput.path;
              modelName = modelInput.name;
              vision = visionInput.path;
              visionName = visionInput.name;
              rocmLib = "${rocm}/lib";
            };
          in
          {
            # The ROCm 5.7 install (one folder): the toolchain a gfx803 engine is compiled against.
            rocm57 = rocm;
            # The engine, compiled from source for the AMD card (gfx803: the RX 570 / 580 / 590).
            strata-engine = engine;
            # The Terminal: the Python code and its pinned packages.
            strata-terminal = python.runtime;
            # The model's tokenizer, exported from the model file at build time.
            strata-tokenizer = tokenizer;
            # The model file itself (the `model` input), as a package.
            strata-model = pkgs.runCommand "strata-model" { } "cp ${modelInput.path} $out";
            # The Terminal, the engine, the tokenizer and the model: `nix run .` serves the pinned model.
            strata = strata;
            default = strata;
          })
      );

      # The apps of every system: the llama.cpp servers everywhere, the commands of this repository on
      # the systems AMD's cards run on.
      apps = nixpkgs.lib.genAttrs systems (system:
        let
          pkgs = pkgsFor system;
          newPkgs = newPkgsFor system;
          amd = nixpkgs.lib.elem system amdSystems;
        in
        {
          # nix run .#llama-cpu -- -m model.gguf -ngl 0
          llama-cpu = {
            type = "app";
            program = "${self.packages.${system}.llama-cpu}/bin/llama-server";
            meta.description = "llama.cpp's server, CPU backend (the comparison's second arm)";
          };
          # nix run .#llama-vulkan -- -m model.gguf
          llama-vulkan = {
            type = "app";
            program = "${self.packages.${system}.llama-vulkan}/bin/llama-server";
            meta.description = "llama.cpp's server, Vulkan backend (the comparison's third arm)";
          };
        }
        // nixpkgs.lib.optionalAttrs amd (import ./nix/apps.nix {
          inherit pkgs newPkgs;
          stratum = self.packages.${system}.strata;
          llamaCpu = self.packages.${system}.llama-cpu;
          llamaVulkan = self.packages.${system}.llama-vulkan;
          rocm = self.packages.${system}.rocm57;
        })
        // nixpkgs.lib.optionalAttrs amd {
          # nix run . starts the server with the pinned model (the Terminal, the engine and the model from
          # the store).
          default = {
            type = "app";
            program = "${self.packages.${system}.strata}/bin/strata";
            meta.description = "Strata: the server with the pinned model (the Terminal, the engine and the model from the store)";
          };
        }
      );

      checks = nixpkgs.lib.genAttrs amdSystems (system:
        let
          pkgs = pkgsFor system;
          newPkgs = newPkgsFor system;
          python = import ./nix/python.nix { inherit newPkgs; };
          terminalSrc = import ./nix/terminal-source.nix { lib = pkgs.lib; };
          toolsSrc = pkgs.lib.cleanSourceWith {
            src = ./tools;
            filter = path: type:
              let name = builtins.baseNameOf (toString path);
              in name != "__pycache__" && name != ".pytest_cache";
          };
          nixSrc = pkgs.lib.cleanSourceWith {
            src = ./nix;
            filter = path: type:
              let name = builtins.baseNameOf (toString path);
              in name != "__pycache__" && name != ".pytest_cache";
          };
        in
        {
          # The package builds and the Terminal's own checks pass.
          strata = self.packages.${system}.strata;
          # The repository's own tests of the Nix helpers (the placement plan and the report).
          py-tools = pkgs.runCommand "strata-py-tools" { nativeBuildInputs = [ python.test ]; } ''
            cp -r ${terminalSrc} terminal
            cp -r ${toolsSrc} tools
            cp -r ${nixSrc} nix
            chmod -R u+w terminal tools nix
            cd terminal
            ${python.test}/bin/python3 -m pytest -q \
              ../tools/test_nix_plan_placement.py ../tools/test_report_inkling_vs_llama.py
            touch $out
          '';
        });
    };
}
