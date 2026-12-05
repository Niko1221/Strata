{ pkgs
, python
, engine
, model
}:

# The model's tokenizer, exported from the model file at build time: the same files the setup writes into
# its pack folder (vocab.json, merges.txt, token_type.json, tokenizer.json, chat_template.jinja).
pkgs.stdenv.mkDerivation {
  pname = "strata-tokenizer";
  version = engine.version;

  nativeBuildInputs = [ python.runtime ];

  dontUnpack = true;
  dontFixup = true;

  buildPhase = ''
    runHook preBuild
    mkdir -p raw converted
    ${engine}/bin/strata-inkling --export-tokenizer ${model} raw
    ${python.runtime}/bin/python3 ${../terminal/tools/inkling_tokenizer.py} \
      --hf-json raw/tokenizer.hf.json --template raw/chat_template.jinja --out converted
    runHook postBuild
  '';

  installPhase = ''
    runHook preInstall
    mkdir -p $out
    cp -r converted/. $out/
    runHook postInstall
  '';

  meta = {
    description = "Strata's tokenizer, exported from the model file";
    platforms = pkgs.lib.platforms.linux;
  };
}
