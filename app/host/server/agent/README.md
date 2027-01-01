# Agent bridge for Strata Harness

This page is for developers who work on the app host's agent code. It lists the files, the frames and routes, and the rules the
bridge enforces. Tests are listed at the end.

Strata Harness 0.2.1 is a separate component built on DeepSeek Harness (`DSH 0.2.1-alpha.3`, commit `57190202`, MIT). The host finds it through
`STRATA_HARNESS_DIR` (or `<STRATA_COMPONENTS_DIR>/harness`), starts one `dsh --profile web` process on a loopback port,
and talks to its Gateway. Nothing here downloads or builds anything.

| File | Job |
| --- | --- |
| `harness-runtime.mjs` | locate the component, start/stop the process, scrub its environment, clean up a leftover process from a dead host |
| `gateway-client.mjs` | HTTP RPC plus the `remote.mux` WebSocket (`$events`, `session/follow`) |
| `profile.mjs` | generate the Harness profile: one route per ready local instance and per saved API connection; credential names only |
| `task-run.mjs` | a scheduled task as the agent |
| `events.mjs` | pure projection of Harness session events into the chat's NDJSON frames |
| `children.mjs` | pure projection of one helper agent's events into its row and its approval card |
| `preset.mjs` | the agent preset (which tools the chat has) |
| `plugins/strata-gate.mjs` | the Manual-mode approval gate (a Harness plugin, loaded by path) |
| `shell-options.mjs` | the programs that only look and their options: one table for the gate and for `closed-places.mjs` |
| `closed-places.mjs` | what the gate asks about blocked folders, key files and other computers: it reads a command and says which closed place it names or reaches |
| `custom-command-run.mjs`, `console-text.mjs` | runs a command tool of the person; reads the output of cmd.exe, which is UTF-8 or an old code page |
| `command-texts.mjs` | which words of a command are one path, which paths the text of a program names (`python -c`, sed, awk, perl), and which words only say something (a commit message), for `closed-places.mjs` |
| `plugins/strata-search.mjs`, `plugins/strata-models.mjs` | the app's web search registered with the Harness; helper agents on a named model |
| `plugins/strata-context.mjs`, `context-budget.mjs`, `context-fit.mjs` | measured context pressure, summaries that fit the window, the check before a message goes out |
| `usage.mjs` | shared usage, cache coverage and timing for parent and helper replies |
| `plugins/strata-results.mjs` | short observations with access to recorded lines from the current session |
| `task-continuity.mjs` | source-backed user directions and tool receipts after compaction |
| `plugins/strata-stream-repair.mjs`, `tool-args.mjs`, `dead-reply.mjs` | broken tool arguments stay text and are refused; a reply that ends with `[DONE]` without a finish reason gets one; a reply without an answer or a call is asked for once more |
| `goal-proof.mjs` | an old goal claims nothing at its end, it names what the app saw: "The assistant says the goal is done." and at most two facts. A command that looks like a check failed (exit code, time limit, signal) and the same words did not end well later; the newest one ended without an error, and what ran after it (what Read only would not let run, whatever its name; a call that never ran is none), or its output speaks of a failure, or it ran no test; nobody saw its end, because it did not stand alone in its call or at the end behind &&. The bar and `/goal` say the same with "When the goal ended:", also after a restart |
| `goal-guards.mjs`, `plugins/strata-hold.mjs` | unknown tools, a claim with nothing behind it and a long request are caught before they cost a round; a goal round stays open while its helpers work, so that it can be called complete when their report comes; a goal round, helper or task waits a minute for its own background command, a goal that only waits up to ten; after a wait of ten minutes in which the command wrote nothing, a round that only waited or looked counts as idle (beside a command of an earlier message each such round does), and four in a row pause the goal; a helper or task is then told once that the command ends with it |
| `goal-view.mjs` | the goals of the engine (`STRATA_GOAL_ENGINE=1`) as a person sees them: one word for each goal (only a goal with a check behind it is "reached"), why, since when, and which buttons do something now. The bar, the answer to `/goal` and the line under the reply of a goal all come from it |
| `goal-given.mjs` | what the check of a goal stood on when the person gave the goal or when its list began: its files and its script in package.json. When somebody else than the person changed that, the goal is at most "please look", with the name of the file. Known limits: when your words name the file (also in an attached text, or as "do not touch it"), the app does not ask who changed it, and it looks neither into folders, patterns and Makefiles nor behind a helper that a new test file puts in the place of the work; when the saved versions are lost, or a goal puts back an older text of yours, it says nothing |
| `goal-look.mjs` | what comes behind the list when the person chose it (start card, `/goal continuous <text>`, `/goal continue`, "Keep improving"): a look is a session that tries the project out and may leave one new test that fails now. Everything else it did goes back, the app sees the test fail twice, then the found goal is worked on like every other one, and stays only when that test turns green and all older ones do. Two empty looks, five found goals in a row that were not reached or ten versions of its own that nobody opened: the run rests, without a request, until a click or a change of the files (looked at once an hour) Behind each goal of the person that was reached in Auto with a changed file, one short session that did not do the work goes through its words once more (a second look, `run.more`; off with the line on the start card, `run.again`, or `STRATA_GOAL_WITHOUT=again`). What it finds becomes a goal in the same way, and when that is not repaired, the goal it belongs to is at most "please look" |
| `goal-card.mjs` | what the start card of a goal needs: the folder, the command that tests this project, why nothing can start now, and one run of a check that the person clicked (only in Auto: elsewhere a program in the closed box could ask for it) |
| `goal-rights.mjs` | goals of the engine in a chat that asks first: two rights for one list and its folder, each given by the person on the start card or on a card: change files (never settings, hooks, packages or names that begin with a dot), and run exactly this check, in the closed box, which writes nothing at all. A check that cannot work there asks each time, and so does one whose files are others now; the card says why. Red in the box and never green there is not known: when the goal is claimed, a card asks for one run outside of it. Nobody answers: the goal waits with that question and its work stays. They stand in the row of the run; the gate asks the host for each call, and they end with the list, a stricter mode, another folder of the chat, or a changed script. A card that nobody answers for ten minutes sets its goal aside with the question (table `ask`); a late yes lets exactly that call go once, and ends like the rights with Read only and another folder. It is used up when the tool starts, and it is for the file as it was when the work of the goal had gone back. Nothing that a command names is opened, but for the files of the project behind a check of the person. While such a check runs, only the page may change anything through the API (`request-guard.mjs`) |
| `plugins/strata-log.mjs`, `strata-rules.mjs`, `strata-shell.mjs`, `strata-skills.mjs`, `strata-fetch-limits.mjs` | Harness warnings in harness.log; the person's rules; folders Windows PowerShell misreads, and the way to files in UTF-16 or the old code page; skills per chat folder; no 300 s limit of the built-in fetch |
| `agent-bridge.mjs` | turns, approvals, Stop and status |
| `awake.mjs` | Windows does not go to sleep while a goal works (a switch in Settings) |
| `chat-now.mjs` | the mode, model, thinking and folder of a chat at this moment, for a goal that starts or goes on without a message |
| `session-ownership.mjs`, `request-receipts.mjs` | session generations, helper identity and durable request claims |
| `session-follow.mjs` | ordered page recovery and deduplication |
| `approval-version.mjs` | workspace and file identity at approval |
| `strata-runtime.mjs`, `chat-lifecycle.mjs` | runtime compatibility, archive, restore and deferred deletion |

## Frames sent on `/api/chat/stream` for an agent turn

`queued`, `start` (`agent:true`), `reasoning`, `delta`, `agent-tool` (upserts a tool card by call id with
`running | proposed | done | denied | error`), `done` (usage, `finishReason`, `cancelled`), `error`, and `notice`
(why a chat is not using the agent). The chat UI renders them with its existing components.

## Routes

- `GET /api/agent/status`: component, routes, active turns, pending approvals (no tokens, no keys)
- `POST /api/chat/approval {sessionId, requestId, toolId, approvalKey, decision: approve|deny}` answers the displayed request once. Use the key from the current proposal. On HTTP 409, refresh the card instead of replaying the answer.
- `POST /api/chat/mode {sessionId, mode: manual|plan|bypass|chat, n}` picks the mode of a chat, at any moment and also before the host knows the chat. A chat has one: `c.pick = { mode, n }`, the word with the greatest number. `n` is the time of the pick in the page, and greater than all that page has heard; a message brings `mode` and `modeN` the same way. So a call may come twice or late. It holds for all that begins from then on and for the running reply (its subscribers receive an `agent-mode` frame after the host verified the preset); a reply that writes a plan stays read-only, and the pick counts from its end on. While that plan waits for a yes, no ended command wakes the chat (`staysQuiet`). The answer comes when the Harness has it, and is what the chat has. All pages hear a new mode before that, by the event `chat-mode`, by `pick` in the first frame of a reply, and by `modes` in `/api/chat/active` after they were away; so for the page that picked, only the answer is an answer. When the Harness does not take it, the chat keeps its old mode, with a newer number, and `why` stands with it in all of these; the answer is 409 or 502. The pick is kept with its number and `why` in a table beside the sessions (session-ownership.mjs, `picks`), also for a chat without a session of its own, so an older word of a window that slept does not count after a restart either. `chat` (Chat only) is Plan for the agent.
- `POST /api/chat/stop {sessionId}`: cancels that chat's Harness session and answers once the turn has ended
- `GET /api/agent/pending?chatId=`

## Behaviour worth knowing

- **Stop is per chat.** `session/cancel` is only an admission; the bridge waits for the durable `turn/end`. Stop before the
  prompt reached the Harness cancels the start. The process is never killed to implement Stop.
  The next message tells the model once that its work was stopped, or it would finish that work.
  The end of a command or helper opens a turn in the Harness by itself. After Stop the Harness holds it before its first request (`chat-rest.mjs` tells it, `plugins/strata-hold.mjs` holds) until the person sends again.
- **A closed tab is not Stop.** The turn keeps running; an approval it needs stays pending until someone answers.
- **Resume.** The chat ID maps to an active session in `session-ownership.sqlite`. The host mirrors it to `sessions.json` for compatibility. Reopening attaches to the existing session. A request claim survives a host restart and blocks automatic replay. The names of the background commands that run stand in the session's row: when the Harness or the app ended, the next request tells the model that they are gone.
- **Models.** Each chat sends its choice; the bridge calls `session/selectModel` for that route before the prompt. A route
  that is gone is a typed `model-unavailable` error, never another model. Keys travel as environment variables named by
  `apiKeyEnv`; the agent's shell does not inherit them, and logs are redacted.
- **No answerer, no hang.** The agent's own questions (`ask_user_question`) are declared unanswerable until the app has a
  surface for them.
- **Fallback.** Without the component the host says so (`/api/agent/status`, a `notice` frame) and the chat runs on the
  direct path with the model the user picked.

## Modes (the Mode menu)

The chat's Mode menu is real Harness behaviour. Each turn the page sends the chat's mode (`mode` in the `/api/chat/stream` body); before the prompt reaches the Harness the bridge puts that chat's session into the matching permission preset with the Harness's own `/permission` command (`commands/execute`), reads the `permissions` projection back, and refuses to start the turn (typed error `mode-unavailable`) if it does not match. The preset table is ours (profile entry `permission`).

| Menu | Preset | Sandbox | Approval | What it means |
| --- | --- | --- | --- | --- |
| Manual (default) | `strata-manual` | open (`danger-full-access`) | `ask` | The Strata gate (`plugins/strata-gate.mjs`) asks BEFORE any change runs: one Approve/Deny card, nothing has happened when it appears, no blocked attempt, no sandbox or PowerShell error. Reads and read-only commands run without a question; anything the gate cannot prove read-only asks. |
| Plan | `strata-plan` | `read-only` | `never` | Nothing can change. A request is rejected without asking anyone, so no Approve card is shown; the card ends "Not allowed in this mode". |
| (not in the menu) | `strata-unattended` | `workspace-write` | `never` | Time-skip trials: work nobody watches changes files in its own folder (a copy) and in TEMP only and never asks. Connected tools, resources of tool servers and saving notes are refused, because they act outside the copy. A request that names this mode gets Manual. |
| Bypass | `strata-bypass` | `danger-full-access` | `never` | Full access without prompts, as before. |

- Manual relies on the gate, so a Manual turn does not start unless the bridge has confirmed the gate is loaded (`/strata-gate` command): without it Manual would be an open sandbox that nobody asks about.
- The gate listens to `tools/pre-execute` (the seam the Harness's own Auto-review layer uses) and returns an `ask` decision; the Harness's approval service then asks, runs the tool only after `allowed-once`, and records the answer. Read-only tools and a short allowlist of look-only shell commands (Get-ChildItem, git status, ...) run unasked, each only with the options listed for it in `strata-gate.mjs` (an unknown option, or one that writes, runs a program, sets something or never ends, asks); MCP and unknown tools ask.
- Web search and web pages (`web_search`, `web_fetch`) ask once per chat in Manual, not once per call. The gate asks through the approval service itself (`webDecision`: "The assistant wants to search the web for: ... Search words go to <service>." / "... open the web page ..."), remembers a yes for the chat (a helper agent shares its chat's answer, and two searches started together share one card), and on a no gives the model `WEB_REFUSAL` ("The person did not allow web access ... Go on without it and say so."). Plan and Bypass are unchanged. Settings -> Tools has a switch, "Let the assistant search the web without asking" (off by default, `webWithoutAsking` in `tools-settings.mjs`, passed to the gate as `config.web.skipAsk`), that skips the question in Manual. A scheduled task has nobody at the card, so its web call is answered no unless that switch is on. Tests: `tests/web-ask.test.mjs`.
- A chat on an own model (the engine, or a server of the own network) starts no helper on an online model, in any mode. `plugins/strata-models.mjs` checks the start of a helper and every request of a helper to a model, so workflows and older helpers are covered. The reason stands below what the chat hears of that helper or of that run of a workflow: the notice of its end, the result, or `job_output`. The switch is Settings -> Tools, "Helpers on online models" (`paidHelpers`, off by default). Turned off, it stops running helpers at their next request. As the target of a helper, a server of the own network with a key counts as online, because it may forward; a chat on it may use that same model for its helpers. A chat on an online model is not limited. Tests: `tests/paid-helpers.test.mjs`.
- Each turn starts in its requested mode and defaults to Manual. The host checks for the gate before enabling Manual. A mode change to Bypass affects future calls. Existing proposals, including helper requests, still need explicit answers and receive new approval keys. Plan refuses pending proposals and clears any previous Manual web grant. Drafting a plan stays read-only. A change that the Harness confirms while the reply ends counts for the chat. When a change fails, ended commands start nothing until a change works or the next message is sent.
- Approvals bind the active turn, session, helper, call, event, policy revision, workspace identity and tool arguments. Native writes and edits also check the target’s filesystem metadata. A changed target requires a new proposal. A shell command or connected tool can affect resources beyond this check.

## Tools

`preset.mjs` is the agent preset: the Harness `standard` preset minus the scheduler (Tasks is the only one), the agent's own question tool (no place to answer) and the Harness's plan mode. `tests/agent-tools.test.mjs` compares the list with the pinned Harness's own file, so a Harness update that adds or renames a plugin fails a test instead of silently dropping a tool.

### Settings -> Tools

What the person chose is saved by `tools-settings.mjs` (inside the host's settings file) and shown by `src/components/SettingsTools.tsx` (`GET/PUT /api/agent/tools`, `POST/PATCH/DELETE /api/agent/tools/custom[/id]`). A change reaches the agent from the next message: the profile carries a `toolsSignature`, and the bridge restarts the Harness (after the running turns end) when it differs.

- Tool groups (`tools-catalog.mjs`): each is one switch in plain words and is one or more preset plugins (`withoutDisabled`); `fetch` and `search` are the two halves of the Harness's `tool-web` (both off drops it). Goals off: `/goal` answers that goals are turned off.
- Web search needs no account. The default is DuckDuckGo's HTML result page (`../web-search-ddg.mjs`), with Bing's plain result page (`../web-search-bing.mjs`) as the second source. Manners, because DuckDuckGo refuses a program that asks fast: a browser User-Agent and the page's own request shape (Referer, Origin, Sec-Fetch-*), one request at a time per source, 2.5 to 4 s apart (random), at most 8 a minute, a 30 minute session cache per question, a cooldown after a refusal that doubles (1, 2, 4 ... 10 minutes, `Retry-After` honoured) during which that source gets no request, no lite-page follow-up after a refusal, one retry for a timeout or a 5xx, a 15 s limit. When every source refuses, the tool answers with `blockedMessage(minutes)`: web search is limited for about that long, nothing was searched, do other work first and search again after that time, and otherwise tell the person about it and about a search key; the turn guard in `agent-bridge.mjs` (see Turn guard) stops a model that retries anyway. **The results come from DuckDuckGo or Bing**; they are not ranked or filtered here. The person may switch to Exa, Perplexity or DeepSeek with their own key (`../web-search-keyed.mjs`; DeepSeek uses the Harness's own provider): the key is saved in the settings file, reaches the agent only as the environment variable `STRATA_SEARCH_KEY`, never the profile file and never the screen (it only learns `keySet`). A keyed service without its key falls back to DuckDuckGo. The profile pins `web.searchProvider` to the chosen id so two usable backends cannot make the choice ambiguous.
- The browser: Playwright's MCP server (`@playwright/mcp`, staged next to the Harness by `app/desktop/scripts/stage-harness.mjs`) on the person's own Chrome, Edge or Chromium (`browser-probe.mjs`), `--isolated` so it never sees their profile. Tools appear as `mcp__browser__browser_*`. In Manual, opening a page, clicking, typing, uploading, running a script in the page and closing tabs ask (plain reasons: "Open the web page ...", "Click on the page: ..."); looking (snapshot, screenshot, console, network, waiting, listing tabs) does not. Plan refuses every connected tool. The screen says plainly when no browser, or no tool server, is found.
- The person's own tools: `instructions` (the tool returns their text; look-only, never asks), `command` (runs their command with the assistant's text in the `STRATA_INPUT` environment variable, never spliced into the command line; asks in Manual, refused in Plan) and `server` (a web address or a program, added as `mcp__custom-<name>__*`; asks in Manual). Instruction and command tools are served by `custom-tools-mcp.mjs` (stdio MCP) from a JSON file the settings module rewrites on every change, so a switch in Settings is seen without a restart.
- `strata-gate.mjs` implements the Manual/Plan rules above (`planDecision`, `unattendedDecision`, `browserDecision`, the look-only instruction server).

## Helper agents (subagents)

- A Harness `subagent/catalog` event on the chat's session creates a row; `children.mjs` folds the helper's `session/follow` (address `{kind:'subagent', parentSessionId, childSessionId}`) into `{type:'agent', agent:{id,name,description,status,durationMs,tokens,updatedAt}}`, the shape the Subagents popover already reads. A helper that finished (a checkpoint) and then streams again is working from its first text, before any `turn/start` reaches the row (#7456). The delegation tools have no card.
- A helper's request for approval is the same card (state `proposed`, id `<helper session>:<call>`), answered with the same `/api/chat/approval`; a chat can only answer its own helpers.
- The run (the chat's one NDJSON response) stays open until the parent is idle, every helper has finished and reported back, and no armed goal is waiting; `done` is sent then.
- Stop: pauses an active goal, interrupts every helper (`subagents/interruptByParent`; `session/cancel` on a helper session is refused by the Harness), cancels the parent, waits; a report that would wake the parent afterwards is cancelled too. The person's own Stop also ends the background commands this turn left running and takes back a message the Harness has not begun; a stop by a guard or the watchdog leaves the commands alone.
- The number of helpers at once is the engine's request slots, with a floor of 4 for a local model and 8 for an API model (`maxActiveSubagents` in the profile). The Harness refuses more with a message the model reads.

## /goal

`/goal` typed in a chat goes to `bridge.goalCommand`: nothing = show the goal, `clear`, `pause` (or `stop`), `resume`, `edit <text>`, `complete`, anything else = a new goal (one unfinished goal at a time; a list that rests between two steps counts, and beside a list that is not done `/plan` is refused too, because a new plan would take its place). While a goal runs the first two, `complete` and the question for the state go to it at once, whatever the setting for messages in a running answer is (`typedGoalAct`). Numbered points count only in the person's own words: the page says how long they are (`words`), attached files stand behind them. The commands count only on their own (`goalVerb`): "/goal clear the old logs" is a new goal. Create/resume use the Harness goal Remotes (`goals/create|get|resume|pause|edit|clear|complete`); the Harness's goal driver runs the rounds and they stream into the chat ("Working on the goal…", with no step counter); the run ends when the goal stops (complete, paused, blocked, round limit - the default cap is the Harness's 256, a run with `maxRounds` is capped) and says how in plain words. After a restart an active goal stays disarmed until `/goal resume`. The last known goal of each chat is kept in `goals.json`, so the bar and Resume work while the Harness is off or its session is gone. A goal waits out a model server that is away (up to 30 minutes), goes on after the PC slept, and is paused after four rounds in a row without a tool call. A goal that the model begins itself (`create_goal` in an ordinary message) is a goal run from that moment (`goalBegan`): the same guard, pause, retries and closing line. A goal that pauses because the model server gives errors or empty replies says so once, in the last frame (`goalRefusal`). While a goal is paused the end of its command starts nothing (`quietWake`); only a command that the person started afterwards wakes the chat (`ownJobs`).

Known limits when the Harness is killed (goals and chats):

- Linux: when the Harness alone dies, a program that a command had started lives on. A goal that goes on may start it a second time, and what the first one still writes counts as the person's. On Windows it ends with the Harness.
- A kill in the middle of a write by a file tool can leave an empty folder `.<file>.<pid>.<uuid>.tmpdir` in the project. It holds nothing and can be deleted.

A Harness that lives but leaves three calls in a row and then the question whether it is there without an answer is ended by the bridge, as after a crash (`unanswered`).

## Thinking and the output budget

The Harness staging script (`app/desktop/scripts/stage-harness.mjs`) applies Strata's guarded pi-ai 1.1.0 patch to its staged copy
(`harness-budget.mjs`, #3684): below 64K the context safety room is at most `min(4096, floor(contextWindow / 16))` and never more
than half the estimated remaining room, so an 8K window keeps output room after a tool result instead of ending with a one-token
cap. The caller's output cap and the one-token floor remain; windows of 64K or more keep the previous calculation. `BUNDLE.json.patches`
records the patch identity, the dependency version and the before/after SHA-256. The desktop build checks those bytes again and
patches a reused stage that contains the known original. Unknown dependency bytes stop the build. The installed Harness is separate.

- Local routes send `chat_template_kwargs {enable_thinking, reasoning_effort}`. The bridge applies the chat's Reasoning setting through `session/selectModel` when the model or effort changes. Each model advertises the efforts its route supports.
- The Harness reserves 30 percent of the local context window for replies (usually 4,096 to 32,768 tokens). The adapter can request up to half the window, capped at 64K. An API model with a window of up to 64K gets the same share and the same half, never more than the maximum its provider lists. The native server measures the rendered prompt, including tools and images, before decoding. Local agent requests with tools require up to 1,024 tokens of reply room, respecting any lower explicit output cap. If that room is unavailable, the server reports context overflow so the chat can be compacted. The chat reports a cutoff and can continue an unfinished tool draft or visible answer within the shared recovery budget. The draft is streamed in `agent-tool-draft` frames.
- After a provider or model switch, new requests retain visible messages and tool calls with their results. Reasoning blocks and provider replay metadata are replayed only to their original route and model. Compaction summarizes the task, verified results, open work, and relevant paths.

## Tasks

`task-run.mjs` runs a scheduled task as the agent: a Harness session of its own (`task:<id>`, dropped after every run), the task's mode (`plan` default, `manual`, `bypass`), and a result built by `../task-report.mjs`. Nobody is at the screen: an approval request is answered "no" at once and reported ("Nothing was changed"). `server/tasks.mjs` stays the only scheduler; it sends a `task` event when a run ends (the page shows a toast).

## Plain words

Failures the person sees are plain sentences with a next step (`AgentUnavailable.message`); the technical text is in `.details` / the `details` field of error and notice frames, and in `/api/agent/status` `detail`. A failed tool's card result is a plain sentence followed by "Details: <original text>".

## Tests

`tests/agent-events.test.mjs` (pure), `tests/agent-tools-settings.test.mjs` (Settings -> Tools, web search, the browser and the person's own tools; the Harness-backed ones need STRATA_HARNESS_DIR and the browser one also Chrome or Edge), `tests/agent-bridge.test.mjs`, `tests/agent-modes.test.mjs` and `tests/agent-host.test.mjs` (need a built Harness:
`STRATA_HARNESS_DIR=<checkout>`, otherwise they skip and say so). The model in those tests is `tests/helpers/scripted-worker.mjs`.
`scripts/agent-flow.mjs` drives the real app in Chrome and takes screenshots.

## Helper agents on a named model (`plugins/strata-models.mjs`, `model-routes.mjs`)

The Harness's `subagent` tool takes an exact `provider` route key and model id. The profile enables the Harness's `subagent-model-selection-settings` with every route the app can reach (local instances and saved API models), and the `strata-models` plugin wraps the two tool definitions the Harness registers for each chat (`subagent`, `list_subagent_models`) in place:

- the model is found from its id, `provider/id`, the name in the model picker, `connection name`, or "local" (any letters). A close guess is not started: the tool answers "Did you mean ...?" and nothing runs until the call is made again with that model. Several fits are listed; nothing fitting lists the models that can be used and says they can be added in Models.
- the tool's own text says when to use it ("ask a subagent", "ask model X"), not to look for the model with shell commands, and not to wait with sleep. The system prompt (`preset.mjs`) says the same, so it reaches every model, local or hosted.
- `list_subagent_models` lists the models by the names the person knows.

If a Harness update renames those tools the wrapping does nothing and `tests/agent-subagent-models.test.mjs` (real Harness) fails.

## Reasoning for API models

OpenRouter sends `reasoning: { effort }` for models whose list advertises `reasoning`. Custom OpenAI Chat connections can select a **Reasoning format** in Settings > Models. Auto recognizes OpenRouter and the DeepSeek preset. Choose Strata for a Strata server, DeepSeek for `thinking` with `reasoning_effort`, Reasoning effort for endpoints that accept `reasoning_effort` alone, or Provider default to let the endpoint choose. A model that explicitly reports no reasoning support keeps the menu disabled.

## Pictures

Pictures are on by default for every model that can read them: an API model reads them unless the person switched it off (Settings > Models > "Read pictures with this model") or its server says it cannot; a local model reads them when it was loaded with Read pictures (on by default). `src/lib/pictures.ts` is the one answer used by the composer and by Send; the agent route declares image input from the same flag. Pictures shown while the agent was off go along with that talk. When a request is too long and pictures are more than half of it, the older half is left out.

## Turn guard (`turn-guard.mjs`)

`progress-guard.mjs` follows the parent and each helper separately. Four copies of the same tool call and result, or twelve steps
without a new successful result, stop the run. New results reset the step budget. A repeated passage can also stop a live reasoning
stream. While helpers are still working, the parent progress guard defers to their own guards. A helper's stop leaves its siblings
running. The stop reason is shown in the work log or chat and replayed when the chat reconnects.

An empty provider completion is reported immediately. Provider retries are reserved for transient failures. When the assistant
finishes without a final answer, the chat tells the person where to find the work already done.

A turn that keeps failing the same way is stopped by the app, never left to the model.

- **Counted, from what the turn shows:** web searches that failed in a row (3), searches in one turn (10 in a plan turn, 25 otherwise), a plan turn that starts its numbered list from `1.` again (4 times), and a context of 93% or more (the Harness's own compaction did not keep up).
- **Stopped the way Stop stops** (`session/cancel`, helpers first) but ended as a normal turn (`done`, not cancelled, no error card), so the plan the model had written is still proposed. The plan card carries the reason (`plan.caution`); any other turn ends with one `delta` frame that has `own: true` and `key` (the English sentence, translated by the page; `GUARD_NOTES` are in the interface catalog in all eight languages). Each sentence says what happened and gives one next step.
- **No hidden summary.** After a guard stop nothing runs unseen; the next message summarises first when it must.
- **Never silent:** a turn that ends (`completed` or `max-tokens`) with no answer text gets "I ran out of room in this chat..." when the last request used 85% of the window or more, otherwise "I stopped without writing an answer..." (not when tool cards were shown, not after Stop, not after an error, which says why by itself). Goal runs have their own ending lines; a goal that repeats itself or makes no progress is paused (`goal-stalled`).
- Tests: `tests/agent-turn-guard.test.mjs` (counting, always; end to end with the real Harness, the scripted model's `searchloop` and `bloat` scripts and `searchMock: 'limited'` on the bridge, which runs the real search code on a pretend web that refuses, no network).

The watchdog in `agent-bridge.mjs` also ends a turn that simply goes quiet: after 4 minutes of model silence, or 20 minutes with a tool still running, it cancels the session and says so plainly (#3886). The person can lift either wait from the app's environment: `STRATA_STALL_MINUTES` and `STRATA_STALL_TOOL_MINUTES` are plain minutes, 0 or negative never ends the turn, unset and garbage keep the shipped default, and a restart applies them either way. The 90 s "the turn never reached the page" cut is a third wait the environment lifts the same way: `STRATA_STALL_LIVE_MINUTES`, shipped at 1.5 minutes; a turn queued behind a busy local engine should wait, not die. The engine's 2 h progress grace is a separate limit and stays as it is. Tests: `tests/agent-stall-env.test.mjs` (the environment, always) and `tests/agent-watchdog.test.mjs` (the watchdog end to end, needs a built Harness).

## Tool calls that could not run (`tool-fix.mjs`, TOOLCALL-B)

A model sometimes writes a tool call the Strata server cannot run: a tool it was never given (`exec`, `psh`), or a call cut off before it closed. The server tries such a reply once more by itself; when the reply it finally sends still has one, it says so in two fields beside the reply (`strata_rejected_tool_calls`: `[{name, reason: "undeclared", closest_declared?}]`; `strata_unread_tool_markup`: `{reason: "cut_off" | "unreadable", chars}`) and leaves the reply's text as the model wrote it. Before 0.2.16 such a turn simply ended, and the person saw the agent stop.

- **Read on the way through.** A local model's route, and an OpenAI-style server on this computer or network, always go through the host's forwarding endpoint (`llm-shape.mjs`), even with every Response setting at its default. Request and reply pass byte for byte; the endpoint reads only a reply line that names one of the two fields and records it with the request's user messages and declared tools. A cloud route is never forwarded. Stop closes the forwarded request at once.
- **Whose turn.** At the end of a turn the bridge takes a marker when one of its request's user messages is a text this turn sent (the message, a correction, a nudge, a queued message) and it was recorded after the turn's newest own event (the start, a tool card, a text sent, a helper's report). The newest user message of a request is not used: the Harness adds its own notes after it. A marker that fits two running chats (the same words in both) is used by neither.
- **What happens.** The turn does not end. The status line says "Asking the model to fix its tool call…", and the model gets a user-role message in the same session: "Tool error: no such tool: exec. Nothing was run. The tools you can call are: … Did you mean pwsh?" (the last sentence only with `closest_declared`), or "Tool error: your tool call could not be read …". Nothing guessed ever runs; a close name is only named.
- **Capped.** Malformed tool calls and output cutoffs share at most two recovery prompts per turn. A successful tool call keeps its result and the recovery count. A reasoning-only cutoff stops with a chat note. A goal round gets the same correction (`correctInGoal`).
- **Rollback.** `STRATA_AGENT_FORWARD=0` in the app's environment goes back to forwarding only while a Response setting differs; then nothing is corrected. Nobody needs it in normal use.
- Tests: `tests/agent-tool-fix.test.mjs` (the texts, the matching, the forwarder byte for byte and its Stop; with the real Harness, the scripted model's `badseq` script).

## Context: measured pressure, summaries that fit, the check before a message goes out

- **`plugins/strata-context.mjs`** (inserted by the profile, like the gate) wraps `tokenMeter.measure` and `llm.stream` in place, once each. Pressure = the last prompt size the model server reported for an answer, plus what changed since priced at the density that measurement showed (`context-budget.mjs`: `pressureNow`, `densityOf`); never lower than the Harness's own price. For a server that reports nothing the density comes from `countTokens`. Node prices are scaled the same way, so the retained tail is in real tokens. A summary request (`purpose: 'compaction'`) that would not fit the window is asked for in pieces: a message bigger than a piece is cut for the request only, each piece builds on the summary before it, a piece the server refuses is halved and tried again. `/strata-context` (a Harness command, like `/strata-gate`) answers `{tokens, window}` for a session so the host can tell the person true figures.
- **`context-fit.mjs`**: before a message is sent the model server counts it (`POST /v1/messages/count_tokens`, its own tokenizer). `decideFit`: send; summarise first and then send (the message fits an otherwise empty chat); or never fits. The last one is not sent: the error frame has `code: 'CONTEXT_MESSAGE_TOO_LARGE'` and the page offers "Attach as a file" (`oversize.mjs`, `/api/chat/oversize`: the text is saved in the chat's folder, the assistant reads it in parts) or "Send a shortened preview". An engine that cannot count lets the message through; the Harness's own compact-and-retry is the net.
- **A failed summary never ends the chat** (`plugins/strata-compaction.mjs`): a cut, empty or refused summary that is due by itself is replaced by excerpts chosen without a model call. Each checkpoint also keeps, from the chat's own log, the first request of the chat or of its newest task (without fields that were corrected later; with the next one when it is as short as a greeting), the newest three, the goal, the open tasks and the commands that still run. Of a message that began a session anew these are its own words and the first wish of the earlier talk; the saved notes beside it stay while there is room. The requests share a quarter of the limit; one that takes more than two thirds of it goes without its code blocks and attachments, then without its middle. A request that still stands behind the summary is not quoted. A summary request carries the tool list of the last chat request, so a local engine reuses its prompt.
- **What a summary leaves and costs:** answers that stay after it keep the first 300 characters of their thinking (the newest 2,000; signed or encrypted thinking stays whole), and the measured pressure knows it (`keptThinking`). A summary is written without thinking where that can be switched off, also on a server of the own network that lists no efforts (`ownServers`; one that refuses the field is asked without it). It may have what the prompt leaves free, 4,096 to 8,192 tokens, and is asked for a length that fits the window, with no copies of files. A server that thinks in spite of the switch gets the larger share, at once when its thinking filled the room.
- **The note behind a summary** (`task-continuity.mjs`) must not send the model back to the start of its work. It carries the person's rules, short skills word for word, the names of the other skills in place of the list that the Harness would show again, and what is certain: files unchanged since they were read, files changed, the last test run with its command and result, and whether something was changed after it. A skill comes with its text of this moment, and not at all when it is switched off. Only without such facts does it ask to verify. In a review at 32K, three things together sent the model back in 7 of 8 answers: the skill to be loaded again, the list again, and "verify"; without all three it was 1 of 8.
- **What must be true behind a summary.** Each change here is judged by these points, in this order.
  (a) The person's words come first: the newest request, the first one of the task and the answers on question cards stand there whole while together they fit a quarter of the point at which a summary starts. Only what is longer is cut, and the cut says how much is missing and where it can be read again (file, picture path), never a bare " … ".
  (b) The model that writes the summary is told the truth about that: what the app adds word for word, and that rules from the middle of a request that is cut are lost unless they stand in the summary.
  (c) Nothing is taken out that the model has not worked with yet. Every result stays whole until a summary has seen it. What is cut after a refused request says so in its place.
  (d) A second summary says what happened since the first one. A copy of the first, a form without content or bare headings is no summary: it is asked once more. When there is still none and the room is needed, the last summary stays whole and excerpts of what happened since stand behind it (all of it excerpts only after a request that was refused for its size). In the excerpts the newest words of the model come before file contents. `/compact` and the summary in front of a long message do not need the room yet: when they fail, the chat stays as it is, and `/compact` says so.
  (e) A model server that is away for a moment (SERVER, TRANSPORT, TIMEOUT, RATE_LIMIT) costs no history: the next step asks again, excerpts come only after three failures in a row, and one counts only when the model has answered the chat since the last one.
  (f) What the note says is true now: which test command ran and how it ended, a skill with its words of this moment and only while it is switched on. A helper gets the same note as a chat.
- **Room in a small window** (review of a small program at 32K: 1, 1, 5 and 4 summaries, 119 to 328 seconds, every check right). (1) Up to 48K the reply reserves a quarter of the window instead of 30 percent and the headroom is 4 percent instead of 12.5: summaries start at 23,593 tokens instead of 20,071 at 32K. (2) No result loses its middle before a summary has read it, in every window, whether a file tool, a command, a web page or a tool server gave it. For some hours old file contents went out before a summary, and the pruner of the Harness cut the middle out of every result above 8,192 characters: the model then invented names, dates and prices that it had not noted (files read at 32K: wrong in 4 of 7 runs; files shown with cat at 64K: 8 of 15 lines in 1 of 4 runs). The price is a summary that comes earlier. The pruner works only after a request that was refused for its size, and its mark says how many lines are missing and where they came from.
- **Windows of 40K or less** (`small-window.mjs`) send about 18 tools instead of 38. `find_tools` names the others; one that was searched for or used comes in at the end of the list and stays. The tools to work with helpers come in together.
- **Tools of tool servers.** Each change of the tool list makes a model server read the whole chat again. A larger local window leaves them out when there are more than 12 (or when they are very long). The first use or the first search that finds one brings all tools of its server when they take at most 8 percent of the window, else what the search found (at most 8). All servers together stay below 20 percent, and the list has at most 128 tools: beyond that the oldest ones that nobody used go when a new one comes, also when that is a tool of the app. What was used stays, also after a restart, and may pass the 20 percent; a summary lets go what was only found. As a hit brings its server, a search does not count parts of words ("how" in "show") and drops weak hits beside a good one. The overlay (`strata-harness/efficiency.mjs`) only words the tools; `small-window.mjs` alone chooses them.
- **`/compact`** is handled by the host (`compactCommand`): the Harness's `/compact`, then a plain line with the measured figures ("The chat was 90% full and is now 38% full"), or "nothing older to summarize" when the newest message is what fills the chat.
- **Visible:** `compaction/start` shows "Summarizing earlier messages..." in the status line; `compaction/end` adds one plain line to the reply. The projector also sends a `context` frame after every model request, so the meter follows the running turn.
- **A refusal that is left** (`CONTEXT_WINDOW_EXCEEDED`) is a plain sentence with the engine's text under Details and the buttons "Summarize and continue" and "Start a new chat". "Try sending the message again" is for other errors only.
- Tests: `tests/agent-context.test.mjs` (arithmetic; the real Harness against the scripted worker with `window`, `charsPerToken` and `noCount`), `tests/oversize.test.mjs`, `tests/context-ui.test.mjs`. The run against a real engine is `scripts/context-e2e.mjs`.

### Context Optimizer

Under **Settings → Appearance → General → Context Optimizer**, enter the `/v1` address of a local OpenAI-compatible chat server
and the exact model ID it reports. Use **Test model** to check the selection format with synthetic text. Set the timeout, then
enable and save. Strata applies the new settings when the next assistant request can safely reload the Harness.

The switch starts off. The optimizer uses the desktop coding assistant's existing automatic and `/compact` paths.
On each eligible compaction it asks a small model to rank excerpts from the old region. Strata copies validated selections in
conversation order and preserves user and developer text from that region. The Harness writes the checkpoint and keeps the original
events and recent conversation. The helper receives candidate text and a short user excerpt. Its input excludes the system prompt,
tool schemas, model reasoning and attachments. It can return only a list of supplied IDs.

Start the model server separately on the same computer. The host uses HTTP on `127.0.0.1` or `[::1]` without credentials or redirects.
Both CPU and GPU model servers can implement this interface. Strata does not install, download or start a helper model.
For example, with an existing llama.cpp installation and compatible GGUF:

```sh
llama-server --model "path/to/small-instruct.gguf" --alias context-helper --host 127.0.0.1 --port 8081 -c 8192 -ngl 0
```

Use `http://127.0.0.1:8081/v1` and `context-helper` in Settings. Use a text instruct model that reliably returns JSON.
The helper cannot select excerpts from the recent tail because the Harness supplies only the older region for compaction.
Strata also keeps the strongest exact term match to the last user message in that older region when it fits.
There is one attempt per compaction, with a bounded number of batches and one overall timeout. If the endpoint fails or
the region contains attachments, exceeds the input budget, or cannot shrink enough with user text intact, the normal
summarizer handles the original request. The internal `/strata-context` command reports the latest attempt for that session,
including byte counts and elapsed time or a fallback reason.

## History / older measurements

- **Search refusals (2026-10):** on a real box two DuckDuckGo searches in 1.2 s answered, the third got HTTP 202, and every DuckDuckGo page refused for many minutes.
  The pacing, cooldown and cache rules above come from that test.
- **Search-heavy `/plan` (2026-10):** every web search was refused, the model searched again and rewrote its plan after each one until the context reached 100%.
  The turn ended with no answer and no message. The turn guard comes from that run.
- **Large log paste (2026-10-22, installed 0.2.1, Gyro-S, 64K):** a 118 KB log was 66,500 tokens to the engine and about 29,500 to the Harness
  (4 characters a token; logs and code are about 2). The engine refused it with a 400. The refusal stayed in the history, so neither the next message nor `/compact` could
  go through, because the summary request carried the same history. `/compact` was also not a command of the app yet: it went to the model as a question. This
  produced `strata-context.mjs`, `context-fit.mjs` and the host's own `/compact`.
- **Output budget:** an earlier local budget of a quarter of the window, capped at 8192, cut big answers off at exactly 8192 tokens.
