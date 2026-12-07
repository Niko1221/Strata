{ lib }:

# The Terminal's own files, without what a machine's setup writes there (the venv, the built engines, the
# run configs and the logs): the package holds the code, not one machine's state.
lib.cleanSourceWith {
  src = ../terminal;
  filter = path: type:
    let
      name = builtins.baseNameOf (toString path);
      machineState = builtins.match "strata-.*\\.(json|log)" name != null;
      # the build trees a local setup leaves in the Terminal's folder (one per backend and per model shape)
      buildTree = builtins.elem name [
        ".venv"
        "build"
        "build-hip"
        "build-cuda12"
        "build-vision"
        "build-vision-hip"
        "build-vision-cuda12"
        "build-hy4"
        "build-inkling2"
        "build-ling32"
        "build-hy4-hip"
        "build-inkling2-hip"
        "build-ling32-hip"
        "dist"
        "release"
        "engine"
        "engine-inkling2"
        "engine-hy4"
        "engine-ling32"
        "engine-sycl"
        "engine-feed"
        "engine-cuda12"
        "__pycache__"
        ".pytest_cache"
      ] || lib.hasPrefix "build-image-" name;
      stray = type == "regular" && (lib.hasSuffix ".pyc" name || lib.hasSuffix ".done" name);
    in
    !buildTree && !machineState && !stray;
}
