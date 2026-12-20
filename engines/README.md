# Engines

Place compiled or downloaded engine binaries here (for example:
`strata-q36`, `strata-nemochonk`, `strata-minicpm5`, etc.) so they are easy to
locate and manage alongside the source checkout.

To build the Mistral 5 NemoChonk engine (`strata-nemochonk`):
```bash
cmake -S engine -B engine/build -DSTRATA_BUILD_NEMOCHONK=ON
cmake --build engine/build --target strata-nemochonk -j
```

This folder's contents (except this README and `.gitkeep`) are ignored by git.
