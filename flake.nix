{
  description = "Strata - run powerful LLM models on ordinary PCs (the development shell has the ROCm toolchain a source build needs, and the llama.cpp builds the comparison uses)";

  inputs = {
    # 24.11 is the last nixpkgs with the ROCm 5.7 packages: ROCm 5.7 is the last ROCm with code for gfx803
    # (the RX 570 / 580 / 590), so a card like that is compiled from source against it (docs/AMD_HIP.md).
    nixpkgs.url = "github:nixos/nixpkgs/nixos-24.11";
    # llama.cpp, the other engine in the comparison (tools/bench/bench_inkling_vs_llama.py).  The tag is the
    # release that has the Inkling-2-Mini architectures (inkling2, inkling2_loop) and the Vulkan backend.
    llamacpp.url = "github:ggml-org/llama.cpp/b12939";
    # The llama.cpp builds need a newer glibc than 24.11 has: the machine's own Vulkan driver (Mesa's RADV)
    # needs GLIBC_ABI_GNU2_TLS, which glibc 2.42 introduced, and that driver is what gives the Vulkan arm a
    # device at all.  This nixpkgs (glibc 2.44) is pinned to the revision the llama.cpp input uses.  The engine
    # build stays on 24.11, which is the last nixpkgs with the ROCm 5.7 packages.
    llamacppNixpkgs.url = "github:NixOS/nixpkgs/c555305170f8bdcc9d420912c04cdf3d6d61d08c";
  };

  outputs = { nixpkgs, llamacpp, llamacppNixpkgs, self, ... }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" ];
      pkgsFor = system:
        import nixpkgs {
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
    in
    {
      devShells = nixpkgs.lib.genAttrs systems (system:
        let
          pkgs = pkgsFor system;
          rocm = rocmRoot pkgs;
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
              # Python: the setup makes its own environment in terminal/.venv.
              python3
              uv
              # The comparison's harness (tools/bench/bench_inkling_vs_llama.py) and the Vulkan build.
              vulkan-headers
              vulkan-loader
              spirv-headers
              shaderc                       # glslc: llama.cpp's Vulkan shaders
              vulkan-tools                  # vulkaninfo: the driver's own report
              mesa                          # the software Vulkan driver (lavapipe), a fallback for a headless check
            ];

            # The ROCm 5.7 the AMD engine is compiled against (ROCM_PATH: the folder setup.py looks at).
            ROCM_PATH = "${rocm}";
            HIP_PATH = "${rocm}";
          };
        in
        {
          default = shell;
          strata = shell;
        });

      packages = nixpkgs.lib.genAttrs systems (system:
        let
          pkgs = pkgsFor system;
          # The llama.cpp builds come from the newer nixpkgs (the newer glibc the machine's Vulkan
          # driver needs); the ROCm 5.7 the engine is compiled against stays on 24.11.
          llamaPkgs = import llamacppNixpkgs {
            inherit system;
            config.allowUnfree = true;
          };
        in
        {
          # The ROCm 5.7 install (one folder): the toolchain a gfx803 engine is compiled against.
          rocm57 = rocmRoot pkgs;
          # llama.cpp, the engine the comparison's other two arms use.
          llama-cpu = llamaCpp llamaPkgs { vulkan = false; };
          llama-vulkan = llamaCpp llamaPkgs { vulkan = true; };
        });

      apps = nixpkgs.lib.genAttrs systems (system:
        let
          pkgs = pkgsFor system;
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
        });
    };
}
