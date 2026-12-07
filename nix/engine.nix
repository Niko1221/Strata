{ lib
, pkgs
, rocm
, rocmClang
, rocmBitcode
, archs ? [ ]
, version ? "0.1.75.2"
}:

let
  hip = archs != [ ];
  archList = lib.concatStringsSep ";" archs;

  # The engine's sources: engine/ of this checkout, without the build trees a local build leaves there
  # (one per backend and per model shape: build, build-hip, build-hy4, build-inkling2, build-ling32).
  engineTree = lib.cleanSourceWith {
    src = ../engine;
    filter = path: type:
      let name = builtins.baseNameOf (toString path);
      in !(type == "directory" && (lib.hasPrefix "build" name || name == "__pycache__"))
         && !(type == "directory" && (name == ".git" || name == ".cache"));
  };

  # The engine's build reads a few files from the Terminal's tools folder (the HIP tuning tools, the vision
  # reader), so the source tree keeps the layout the build expects: engine/ next to terminal/.
  toolsTree = lib.cleanSourceWith {
    src = ../terminal/tools;
    filter = path: type:
      let name = builtins.baseNameOf (toString path);
      in name != "__pycache__";
  };

  src = pkgs.runCommand "strata-engine-source" { } ''
    mkdir -p $out/terminal
    cp -r ${engineTree} $out/engine
    cp -r ${toolsTree} $out/terminal/tools
    chmod -R u+w $out
  '';
in
pkgs.stdenv.mkDerivation {
  pname = "strata-engine";
  inherit version;

  inherit src;

  nativeBuildInputs = [
    pkgs.cmake
    pkgs.ninja
    pkgs.pkg-config
  ]
  ++ lib.optionals hip [ rocmClang ];

  # The ROCm the engine runs on: its libraries are in the RPATH, so the engine finds them from the store.
  buildInputs = lib.optionals hip [ rocm ];

  # The same environment the setup's HIP build has (terminal/setup.py: build_engine_hip).
  ROCM_PATH = "${rocm}";
  HIP_PATH = "${rocm}";
  HIP_PLATFORM = "amd";
  HIP_COMPILER = "clang";
  HIP_RUNTIME = "rocclr";

  # The flags setup.py gives the engine's HIP build, so the Nix engine and the setup's engine are the same
  # program.  The build runs cmake by hand: the flags with spaces in them have to keep their quotes.
  configurePhase = ''
    runHook preConfigure

    export PATH=${rocm}/bin:${rocmClang}/bin:$PATH
    export LD_LIBRARY_PATH=${rocm}/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

    cmake -S engine -B build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX="$out" \
      -DSTRATA_ENABLE_HIP=ON \
      -DSTRATA_ENABLE_CUDA=OFF \
      -DSTRATA_BUILD_TESTS=OFF \
      -DSTRATA_Q6K_EXPERTS=ON \
      -DSTRATA_BUILD_INKLING=ON \
      -DSTRATA_BUILD_HY4=OFF \
      -DSTRATA_PORTABLE=ON \
      -DCMAKE_PREFIX_PATH="${rocm}:${lib.makeLibraryPath [ rocm ]}" \
      -DCMAKE_HIP_ARCHITECTURES="${archList}" \
      -DCMAKE_HIP_COMPILER="${rocmClang}/bin/clang++" \
      -DCMAKE_HIP_COMPILER_ROCM_ROOT="${rocm}" \
      -DCMAKE_HIP_FLAGS="-isystem ${rocm}/include --rocm-path=${rocm} --rocm-device-lib-path=${rocmBitcode}" \
      -DSTRATA_ROCM_BITCODE_PATH="${rocmBitcode}"

    runHook postConfigure
  '';

  # Both programs the Terminal needs: the engine (strata) and the Inkling shape engine (strata-inkling).
  buildPhase = ''
    runHook preBuild
    cmake --build build --target strata
    cmake --build build --target strata-inkling
    runHook postBuild
  '';

  installPhase = ''
    runHook preInstall

    find_binary() {
      for candidate in "build/$1" "build/Release/$1" "build/src/inkling2/$1" "build/src/inkling2/Release/$1"; do
        if [ -f "$candidate" ]; then
          echo "$candidate"
          return 0
        fi
      done
      echo "the build did not produce $1" >&2
      exit 1
    }

    mkdir -p $out/bin
    install -m755 "$(find_binary strata)" $out/bin/strata
    install -m755 "$(find_binary strata-inkling)" $out/bin/strata-inkling

    # The stamp the Terminal reads beside the engine (the benchmark report and the server read it).
    cat > $out/bin/BUILD.json <<JSON
    {
     "source": "nix",
     "backend": "hip",
     "version": "${version}",
     "archs": [${lib.concatMapStrings (arch: "\"${arch}\"") archs}],
     "rocm": "5.7",
     "lib_dirs": ["${rocm}/lib"]
    }
    JSON

    runHook postInstall
  '';

  meta = {
    description = "Strata's engine, compiled from source for the AMD card (${lib.concatStringsSep ", " archs})";
    platforms = pkgs.lib.platforms.linux;
  };
}
