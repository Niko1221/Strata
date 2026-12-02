"""What the entry points are ALLOWED to do differently, with the reason.  Everything else must be identical in every machine class x model set:
`strata launch`, the app's plain Load and the app's Models-screen Load start the engine with the same arguments and the same environment.

The golden files are the data; `test_entry_points_agree.py` applies this list to them.  A new difference has to be added here WITH a reason, which is the review."""

#: Run-config keys that differ between the Terminal and the app by design (app vs launch).
BY_DESIGN = {
    "arch": "the app records the validated serving architecture explicitly; the Terminal infers Qwen3.8 from its model arguments",
    "hakua_harness": "the Hakua desktop fork creates its own local principal and private memory root; the unconfigured Terminal has none",
    "api_key": "the app generates its own key; the Terminal asks for none unless --api-key",
    "aliases": "the app lists the API model names clients may use",
    "port": "the app's engine listens on 18500, the Terminal's on 8080 (or --port)",
    "fit_max_tokens": "the app asks the engine to shorten a requested answer to the room left in the context (the agent asks for long answers)",
    "mcp": "the app keeps its tool-server settings in the run config",
    "effort_position": "the app's Load writes \"end\" (the reasoning-effort override goes to the trailing turn, so changing the thinking effort mid-chat never flushes the cached conversation prefix; #458 / #7241); the Terminal keeps the engine's default \"start\" unless the config says otherwise (owner/app a0fb0aa89f)",
    "log": "the app writes the engine log into its install folder, the Terminal into the folder it was started in",
    "engine_ready_s": "how long the app waits for the engine to answer; the Terminal derives its own wait from the model's size",
    "args_derived": "launch's own bookkeeping stamp of the arguments it derived (a copy of args)",
    "args_written": "launch's own bookkeeping stamp of the arguments it wrote (a copy of args)",
}

# Only these exact disabled values differ for the fork's isolated principal.
# test_entry_points_agree validates the complete principal and rejects changed
# values or duplicate flags before comparing the remaining engine arguments.
HAKUA_PRIVATE_CACHE = {"--prompt-cache": "0", "--conversation-cache-mib": "0"}

#: Environment variables the engine start adds, which differ by design.
ENV_BY_DESIGN = {
    "STRATA_DS4_SLOT_DIR": "DeepSeek's saved-conversation folder: in the app's install folder, in the Terminal's launch folder",
}

#: Intended differences of the Models-screen Load alone.
MODELS_SCREEN = {
    "drafting": "the Models screen's Load saves the person's Drafting choice ('auto' unless they changed it) into the model's settings; launch and the plain Load save none",
}

#: The request-slot rule (CLEAN-1A item 1a.6, owner decision 11-07).  Not a difference to allow but a fact the golden files pin: with the plain Load following Auto, NVIDIA 72 GB
#: runs DFlash2, which answers one request at a time, so the app writes no `parallel` and no `--batch ... --batch-mtp` there, exactly as the Models-screen Load always did.
#: (On main the plain Load ran the MTP and wrote `parallel: 3`; that was a consequence of the missing drafter, not a policy.)  The app's own default of several request slots
#: (app/host/server/native-parallel.mjs) applies to a run that is not DFlash2; no cell of the matrix needs it.
REQUEST_SLOTS = "no cell writes `parallel` from either app entry point"
