{ lib }:

# The Terminal's own files, without what a machine's setup writes there (the venv, the built engines, the
# run configs and the logs): the package holds the code, not one machine's state.
lib.cleanSourceWith {
  src = ../terminal;
  filter = path: type:
    let
      name = builtins.baseNameOf (toString path);
      machineState = builtins.match "strata-.*\\.(json|log)" name != null;
      buildTree = builtins.elem name [
        ".venv"
        "build"
        "build-hip"
        "build-hy4-hip"
        "build-inkling2-hip"
        "dist"
        "release"
        "engine"
        "engine-inkling2"
        "engine-hy4"
        "engine-sycl"
        "engine-feed"
        "engine-cuda12"
        "__pycache__"
        ".pytest_cache"
      ];
      stray = type == "regular" && (lib.hasSuffix ".pyc" name || lib.hasSuffix ".done" name);
    in
    !buildTree && !machineState && !stray;
}
