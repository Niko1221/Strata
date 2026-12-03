{
  description = "Strata - run powerful LLM models on ordinary PCs (the development shell has the ROCm toolchain a source build needs)";

  inputs = {
    # 24.11 is the last nixpkgs with the ROCm 5.7 packages: ROCm 5.7 is the last ROCm with code for gfx803
    # (the RX 570 / 580 / 590), so a card like that is compiled from source against it (docs/AMD_HIP.md).
    nixpkgs.url = "github:nixos/nixpkgs/nixos-24.11";
  };

  outputs = { nixpkgs, self, ... }:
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
        in
        {
          # The ROCm 5.7 install (one folder): the toolchain a gfx803 engine is compiled against.
          rocm57 = rocmRoot pkgs;
        });
    };
}
