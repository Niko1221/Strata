{ pkgs
, python
, engine
, tokenizer
, terminalSrc
, model
, modelName
, vision
, visionName
, rocmLib
, version ? "0.2.23"
}:

# The packaged Strata: the Terminal (the Python code and its pinned packages), the engine compiled for the
# card, the tokenizer exported from the model and the model file itself.  Everything comes from the store,
# so the same inputs give the same program on every machine.
let
  # The model's name as the server shows it: the file's own name, without its suffix.
  modelLabel = pkgs.lib.replaceStrings [ "." ] [ "-" ]
    (pkgs.lib.toLower (pkgs.lib.replaceStrings [ "_" ] [ "-" ] modelName));
in
pkgs.stdenv.mkDerivation {
  pname = "strata";
  inherit version;

  nativeBuildInputs = [ python.runtime ];

  dontUnpack = true;
  doBuild = false;
  dontFixup = true;

  installPhase = ''
    runHook preInstall

    mkdir -p $out/bin $out/share/strata $out/share/strata/model
    cp -r ${terminalSrc} $out/share/strata/terminal
    cp -r ${tokenizer} $out/share/strata/tokenizer
    cp ${./plan_placement.py} $out/share/strata/plan_placement.py

    # The model files under their own names: the store calls a single-file input "source", and the
    # Terminal's plan reads a model by its header (the links point into the store: the files are not
    # copied a second time).
    ln -s ${model} $out/share/strata/model/${modelName}
    ln -s ${vision} $out/share/strata/model/${visionName}

    # The run config the server reads.  The state folder (__STATE__) is filled in by the wrapper: the store
    # is read-only, and the engine's log and working folder have to be writable.
    cat > $out/share/strata/strata.json <<JSON
    {
     "exe": "${engine}/bin/strata-inkling",
     "args": [
      "--native",
      "$out/share/strata/model/${modelName}",
      "--max-context",
      "32768",
      "--vision",
      "$out/share/strata/model/${visionName}"
     ],
     "cwd": "__STATE__",
     "tokenizer": "${tokenizer}",
     "model_name": "${modelLabel}",
     "arch": "inkling2_loop",
     "log": "__STATE__/strata.log",
     "lib_dirs": ["${rocmLib}"],
     "port": 8080,
     "drafting": "off",
     "parallel": 1,
     "backend": "hip"
    }
    JSON

    install -m755 ${./strata-wrapper.sh} $out/bin/strata
    ln -s ${python.runtime}/bin/python3 $out/bin/python

    runHook postInstall
  '';

  meta = {
    description = "Strata: the Terminal, the engine and the model, ready to serve";
    platforms = pkgs.lib.platforms.linux;
  };
}
