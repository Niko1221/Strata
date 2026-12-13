# Qwen4 setup and response language after 0.11.17

When you choose a Qwen4 model, the desktop app can receive a run ID such as
`qwen4-35b-q4_k_m`. The installer expects the catalog size `Q4_K_M` and its
family. The app looks up an exact, unique, offered entry. It keeps the folder
you selected for your GGUF. After setup the app uses the catalog's run ID
to save your context choice and to load the model. Control still validates
unknown or ambiguous selections.

For an API server, add this top-level setting to the existing run configuration
and restart the service when all requests have finished.

```json
{
  "reply_language": "auto"
}
```

The server uses the latest human message to suggest a language for prose.
It has specific hints for Japanese, Chinese and English, and a general hint
for other languages. The hints are fixed strings. This adds prompt tokens and
can change the reusable prefix. The server skips the hint for recognized
translation, language and exact-format requests. The existing Japanese
output setting takes priority. Remove the key to disable the feature.

A hint can misidentify mixed text and cannot guarantee an answer in a given
language. It leaves GGUF weights, sampling and token biases alone. If you set
a fixed bias file, its exclusions still apply to every request. Check that
setting separately if the model cannot reproduce ordinary words.

## Reproduction

Run `node --test tests/native-install-id.test.mjs` from `app/host`, and
`python -m unittest serve.test_reply_language` from `terminal`. The focused
Windows checks passed 3 desktop cases and 12 server cases. A local HTTP fixture
using the Qwen4 template also passed four requests in each of three settings
(absent, auto and unrecognized). Those requests used a simulated engine.

In the broader desktop run, the existing onboarding picture test failed on
both the baseline and the changed tree. The full server run on an earlier
revision of the helper had failures and was stopped after exceeding its time
limit. These checks do not measure the change in model quality. The 0.11.17
installer predates both changes.
