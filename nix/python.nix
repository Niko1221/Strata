{ newPkgs }:

let
  python3 = newPkgs.python312;

  runtime = python3.withPackages (ps: with ps; [
    numpy
    jinja2
    pyyaml
    regex
    tqdm
    requests
    pillow
    psutil
  ]);

  # The same, plus the packages the checks need (terminal/requirements-dev.txt).
  test = python3.withPackages (ps: with ps; [
    numpy
    jinja2
    pyyaml
    regex
    tqdm
    requests
    pillow
    psutil
    pytest
    textual
  ]);
in
{
  inherit runtime test;
}
