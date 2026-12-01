{
  description = "Strata - Run powerful LLM models on ordinary PCs";

  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs/nixos-23.11";
  };

  outputs = { nixpkgs, self, ... }: let
    system = "x86_64-linux";
    pkgs = nixpkgs.legacyPackages.system;
  in {

    devShells = {
      x86_64-linux = pkgs.mkShell {
        name = "strata-dev";
        buildInputs = with pkgs [
          # Build tools
          gcc git cmake make
          # ROCm/HIP build dependencies
          rocm-llvm-clang rocm-llvm-libcxx rocm-llvm-runtimes
          rocm-comgr rocm-runtime
          # Additional tools needed for engine build
          python312Packages.pip
        ];
        PATH = [
          ./bin
          pkgs.path/bin
        ];
      };
    };

    packages = { config, self, ... }@args: let
      pkgs = nixpkgs.legacyPackages.x86_64-linux;
    in {
      strata-engine = pkgs.mkDerivation {
        name = "strata-engine-builder";
        # Engine build happens via setup.sh, not through this derivation
        nativeBuildInputs = with pkgs [
          gcc git cmake make
          rocm-llvm-clang rocm-llvm-libcxx rocm-llvm-runtimes
          rocm-comgr rocm-runtime
        ];
        # No output - the engine is built by setup.sh
        "";
      };
    };

    # Outputs that make the dev shell available
    devShell.x86_64-linux = devShells.x86_64-linux;
  };
}