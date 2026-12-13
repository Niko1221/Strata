# SafeConstellations for Strata Hakua

This optional command evaluates a saved Qwen4 trajectory and creates a separate
control-vector GGUF for a matching task. It does not change model weights,
save a startup flag or collect data from chat. Use the same model and layer
convention for the samples and the input. You need your own hidden states.
The standard chat API returns text and does not provide these arrays.

The memory bank and steering modules come from
[zapabob/safe-constellations](https://github.com/zapabob/safe-constellations/tree/25746fc702c2f25a65c3acbe8ec8b77304749547)
under the [MIT license](safe_constellations/LICENSE). This package uses its
task identification and adaptive layer selection. Strata Control checks the
additive transform and writes a native control vector. No weights, recordings,
trajectories or task samples are bundled.

## Prepare the data

Use local NumPy files without pickled objects. For a Qwen4-35B-A3B trunk,
`L` is 40 and `D` is the model's embedding length. The draft layer is excluded.

* `samples.npz` contains `layers`, a finite floating-point array of shape
  `(N, L, D)`, and Unicode string arrays `task` and `behavior` of length `N`.
  Each task needs at least three `target` and three `refusal` examples.
* `trajectory.npy` contains one finite floating-point array of shape `(L, D)`.
  Use zero-based model layer indices. The native engine skips direction 0.

## Run on Windows

Extract the ZIP and open PowerShell there. Replace the example paths and
task name with your own. Only allow tasks you have reviewed for this use.

```powershell
$control = Join-Path $env:LOCALAPPDATA 'Programs\Strata\control'
$arguments = @('.\strata_sc.py', '--control', $control, '--model', 'D:\Models\example-trunk40.gguf',
  '--samples', '.\samples.npz', '--trajectory', '.\trajectory.npy', '--allow-task', 'translation')
& "$control\python\python.exe" @arguments
& "$control\python\python.exe" @arguments --out .\translation.gguf
```

The first command reports the match without writing anything. The second
creates a new file only if the task matches, confidence reaches 0.85 and at
least one usable direction exists. A higher `--threshold` is supported.
Use a new file name on a volume supporting hard links. Check `written` before
using the result. A previous output is never replaced.

For that same task, a compatible native Strata engine accepts
`--control-vector-scaled D:\Vectors\translation.gguf:1.0 --cvec-mode add`
with its ordinary model arguments. Use the actual output path. This is a
fixed vector for that launch. It will apply to other prompts on the same
engine until stopped. Do not reuse it across unrelated tasks. The tool does
not classify subsequent prompts or decide whether a request is safe.
To return to baseline, launch without the vector options.

The tests use synthetic hidden states. No improvement in real answers has
been measured.
