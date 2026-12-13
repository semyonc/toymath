# AGENTS.md

Guidance for coding agents working in this repository. `CLAUDE.md` imports
this file — keep this the single source of truth.

## Project Overview

ToyMath is a LaTeX-native symbolic mathematics system: LaTeX in, LaTeX out,
expressions stored as a notation DAG (not a syntax tree). It runs as a
Jupyter kernel, a console app, and an agent-facing CLI.

Two layers coexist:

1. **Agent-scoped verified-derivation primitives** — the current focus
   (developed on topic branches). The agent (or user) decides strategy; each
   primitive executes one narrow, named, mechanically checked step; an
   independent numeric oracle spot-checks every transformation; the session
   ledger is the replayable artifact. Read `docs/PRIMITIVES.md` and the
   relevant domain `SKILL.md` before touching this layer.
2. **Legacy fixed-point engine** — the original autonomous simplifier
   (`processor.py` + `cmd_*.py` rewrite commands). Still powers plain math
   cells in the kernel/console. Kept working, deliberately not extended
   (see guardrails below).

## Key Files

| File | Purpose |
|------|---------|
| `engine/primitives.py` | Shared parse/write, binder/substitution, result-record, and independent numeric-oracle infrastructure |
| `engine/tactics/*.py` | Static tactic implementations grouped by owning skill (`core`, differentiation, equations, integration, limits, finite operators) |
| `engine/tactic_registry.py` | Single allowlist/schema for tactic invocation, CLI generation, replay dispatch, provenance validation, and skill ownership |
| `engine/tactic_skills.py` | Discovery and progressive rendering of committed domain skills |
| `engine/strategy_routes.py`, `engine/strategy_routes.yaml` | Strategy route records: one schema-validated record per known problem shape, a hybrid shape matcher, and the conditional renderer that appends a matching route to a run's initial developer instructions |
| `engine/stop_nudge.py` | The stop-reason nudge: lexical retrieval of the delivered route stage that answers a `set_open` reason, guarded by the refusal witness, and the advisory reply that quotes it |
| `engine/context_prewarm.py` | The preparation stage: one tool-less model call selects the run's skills and route record from a library manifest before the executor starts; strict closed-set parser, union with the lexical match, fail-open fallback |
| `engine/polyrat.py` | Canonical core for the rational fragment: sparse `Poly`, `RatFunc` with cancellation, `to_ratfunc`/`ratfunc_to_notation` |
| `engine/ledger.py` | Step ledger: JSON persistence, assumption accumulation, replay verification |
| `engine/references.py` | `@s12.rhs`-style references to recorded results: grammar, selectors, and the `refs`/`input_ref` re-resolution that record and replay share; resolved only in `tactic_registry.invoke_agent` |
| `toymath_cli.py` | Agent-facing CLI; one deterministic JSON object per call |
| `engine/agent_do.py` | `do!` Jupyter endpoint: session, the two canonical `ToolBinding` sets — script form (`run_cell`, `set_open`) for every non-proof run, tool form (`load_skill`, `run_tactic`, ledger controls) for proof mode — cancellation wiring, result finalizer |
| `engine/agent_backends/` | Provider seam: `base.py` (request/outcome/cancellation/dispatcher), `openrouter.py` (Agents SDK), `codex.py` + `codex_transport.py` (experimental personal Codex) |
| `engine/agent_config.py` | Notebook-local `AgentRoute`, `backend!` resolution, backend-neutral status |
| `engine/model_config.py`, `engine/models.yaml` | Notebook-local `model!` selection and configured OpenRouter model/provider endpoints |
| `jupyterlab-extension/src/index.ts`, `labextension/` | Native JupyterLab completion popup, notebook-local live model title, and rendered cell input; TypeScript source and committed prebuilt bundle |
| `engine/cell_input.py` | Read-only readings of a cell's raw source: how it splits into statements, and what it renders as in the notebook |
| `engine/expr_commands.py`, `engine/prompt_commands.py` | Composite/inline command resolution; notebook prompt-commands loaded from `commands/*.md` |
| `engine/plot_sandbox.py` | Sandboxed figure backends for `do!`: Python under Pyodide/Deno (`pyodide_runner.mjs`), TeX under node-tikzjax (`tikz_runner.mjs`) |
| `engine/script_sandbox.py`, `engine/script_runner.mjs`, `engine/script_library.py` | Script cells: `ScriptHost` owns one persistent Deno + Pyodide process per run and serves each frame of its synchronous JSON-line bridge through `invoke_agent`; the runner is the Deno entry; the library (handles by reference, one function per tactic) runs INSIDE the sandbox and is sent in the `init` frame |
| `engine/script_form.py` | The script form, the agent surface of every non-proof run: its prompt (rules + registry-generated function reference), the kernel-built reply after each cell, and the per-run `CellRunner` that owns the run's `ScriptHost` |
| `engine/processor.py` | MathProcessor, Calculator — legacy fixed-point iteration engine |
| `engine/notation.py` | Symbol, Func, Notation — DAG representation |
| `engine/replicator.py` | Base class for graph walking (visitor pattern) |
| `engine/LatexParser.py`, `engine/lexer.py` | LaTeX → notation (ply-based) |
| `engine/LatexWriter.py` | Notation → LaTeX |
| `engine/comparer.py` | Structural pattern matching (used by lemmas/rewrite) |
| `engine/cmd_mul.py`, `engine/cmd_add.py` | Legacy rewrite commands: fraction/power rules |
| `engine/classic_canonical.py` | Bounded adapter letting `mul!`/`add!` share `polyrat`'s canonical forms on their commutative rational fragment; unsupported notation falls back to the procedural path |
| `engine/frac_utils.py`, `engine/value.py` | Fraction utilities; IntegerValue/FracValue/FloatValue |
| `engine/mathShell.py` | Kernel shell: cell dispatch (`do!`, notebook commands, math cells) |

## Architectural Guardrails

- **Do not grow the fixed-point rewrite rules** (`cmd_mul.py`/`cmd_add.py`)
  to fix polynomial or rational defects — canonical forms in `polyrat.py`
  are the answer there. The rewrite layer is frozen except for genuine bugs.
- The primitives layer never gains `solve`, `simplify`, autonomous
  `integrate`, or a general `factor`. Smart operations are split into named
  tactics the agent chooses between (`integrate_by_parts`, `factor_gcd`,
  `factor_quadratic`, …).
- **Record assumptions, don't prove them** — e.g. dividing both sides by a
  non-constant records `arg ≠ 0` in the step.
- Every transforming primitive returns
  `{ok, op, args, input, result, assumptions, check}` and is spot-checked
  by the numeric oracle (or marked exact). An unchecked transformation is a
  regression. A `skipped` check is recorded and shown as unchecked, which
  is honest only when the oracle genuinely cannot reach the input; measured
  (gen 106 audit): a check leg can be DEAD on inputs the oracle evaluates
  fine (`substitute`'s leg dropped the variable from the sample point, so
  every `x -> x+1` recorded unchecked and a planted wrong result could not
  be accused), and a symbolic walk can RECORD what it could not read (the
  product rule differentiated across an `\int` that was not the head
  factor). Audit `ok`+`skipped` records on opaque-atom inputs, not only
  `disagree`.
- The numeric oracle must share **nothing** with the symbolic code path —
  the two independent trust legs are the design.
- The oracle's infinite-tail ladder is CUMULATIVE — each rung adds one
  graded decade slab and the rungs are running sums — like the singular
  ladder beside it. LANDMINE (gen 107, user-reported): a rung that
  re-integrates the whole `[1, 10^k]` span grades its slabs relative to
  that span, so at the `10^7` rung the slab nearest the finite bound is
  ten units wide, and any integrand with a feature of scale one there
  (`1/(1+x^4)`, `\ln^2 x/(1+x^4)`, `x e^{-x^2}`) fails the leg's own
  Richardson bar — "did not converge" on a benign, smoothly decaying
  tail. The ladder had been measured only on tails smooth at the scale of
  the whole interval (`\cosh`, `x^{s-1}/(1+x)`). Both copies (the value in
  `_truncation_ladder_value`, the door's check in `numeric_improper_check`)
  must stay parallel.
- A definedness witness is DIRECTIONAL for a substitution. `equal?` reads a
  point where exactly one side is defined as a difference, which is right
  for a general equality and WRONG for `integrate_substitute`'s identity
  `g(u(x))u'(x) = f(x)`: that is a claim about where `f` lives, and a
  reconstruction that happens to extend further (`\ln^2(x^4)` against
  `\ln^2 x`) refused every correct even-power substitution on a `\ln`
  integrand (live, three times, Codex). The door now asks `equal?` the
  one-directional question (`on_domain_of`, internal, not a tactic
  argument) and takes `--assuming` for a region where `u` is not invertible
  (`(x^4)^{3/4}` is `|x|^3`). `rewrite_as`/`integrate_rewrite` keep the
  symmetric verdict on purpose (item 40's domain-widening question).
- A `disagree` verdict needs evidence too. It is a positive claim that two
  expressions differ and it bars the step from the ledger permanently, so
  `numeric_spot_check` first measures its own noise at the sample point
  (`_eval_noise`: how far the evaluation moves under a one-ULP nudge, which
  the same intermediate magnitudes amplify as they amplify round-off) and
  leaves a gap it cannot resolve undecided. LANDMINE: without this, a
  transformation the engine produced ITSELF was refused — `expand` of
  `(x+y)^{16}` disagreed with its own canonical output because the
  intermediate terms exceed the result by eighteen orders of magnitude, and
  the agent was told to "correct the arguments" it could not correct. The
  guard is deliberately not a hiding place: measured separation is 0.8 for
  that false accusation against 10^12 and up for genuine differences,
  including one corrupted coefficient inside a degree-16 expansion.
- A **decision record** (`decide`, core skill; `engine/decisions.py`) is
  the agent's stated intent for the moves that follow, and COVERAGE is what
  the ledger established under it, computed from the records by the readers
  designation already uses and rendered beside every decision (*supported by
  s4–s6* / *proposed*). Annotation, never authority: the `decision` tag on a
  step sits outside the step hash, replay validates a decision's own hash and
  then consults it for nothing, and admission, provenance, designation and
  branch topology never read it. Do not let a verdict, a gate or a
  provenance walk ever depend on it. LANDMINE: the core skill's rendered
  text IS the always-on prompt, pinned to the byte by `unittests_prewarm`
  and capped below 10,000 characters with the tool schemas — a tactic added
  to core, or a sentence added to its SKILL.md, must be paid for by trimming
  wording elsewhere (never by dropping a measured rule).
- A **reference** (`@s12`, `@s12.piece[0]`, `@goal`; `engine/references.py`)
  is an ID, resolved against the session's own record and nowhere but
  `tactic_registry.invoke_agent`. LANDMINE: never resolve one by text
  linking — `_chain_links` is symmetric (wrapper links body, body links
  wrapper), and "the step this text links to" swapped a limit for its body.
  The step's `refs`/`input_ref` sit outside the hash and are re-resolved by
  both `Ledger.record` and `replay`, so the selector readers are part of the
  replay contract: changing one fails old references, which is the right
  failure, and the golden selector tests say so. The chain readers
  (`premises`/`_is_derived`, `_derived_part_source`, the `_chains_to_goal`
  back-walk, the branch-marker gate, `_validate_conclusion`) read a recorded
  `input_ref` FIRST, through `ledger._input_citation`, and fall back to text
  only for typed input. Three rules, each pinned by a test that one-rule-off
  mutants fail: a WHOLE step reference is a chain edge (a same-text twin is
  not the step cited); a PART reference is a provenance edge, never a chain
  edge (derived-as-a-part, and it stops a goal walk, for a part of `@goal`
  too); only the input-bearing argument decides derivedness
  (`system_assemble`'s typed target stays a stated premise). `_chain_links`,
  `covers_goal` and `continues` keep their op-blind meanings, the goal
  walk's root test is unchanged, and the walk never leaves the run: a
  citation of an earlier run's step is no predecessor, because widening it
  would close one run's goal on another run's work. ACCEPTED PROPERTY, not
  an oversight: a saved reference edited to name a step with
  character-identical result text still replays verified, and the goal walk
  read from that file follows the twin. It cannot name a step whose result
  differs, and every step is still re-run — the edit chooses between two
  true citations. Do not "fix" it by hashing `input_ref`: the step hash is
  an unkeyed label over `op|input|result` that replay never compares for a
  transforming step (it re-runs the step instead), so hashing the reference
  would stop no edit and would give one checked step two identities
  depending on how its input arrived. One test pins the property so that
  changing it is a decision.
- Never mutate an input notation; build results into fresh/cloned ones.
- Say "mechanically checked", never "proved".
- Skill Markdown guides tactic choice; it never grants execution authority.
  Only the allowlisted registry can invoke code or admit replayable steps.
  A **strategy route record** has exactly the same status — steering, never
  authority. It touches no ledger, no oracle and no replay; a heuristic shape
  match may steer, but must never by itself gate `set_result` or any other
  control. Records live in `engine/strategy_routes.yaml`, one per known
  problem shape, and are delivered CONDITIONALLY into a matching run's
  initial developer instructions (never behind `load_skill` — a route meant
  to prevent a premature open outcome cannot depend on the agent already
  having made the right discovery call). Zero always-on characters; a
  matching run does spend the rendered block's context. Its unit is a STAGE
  WITH A REASON plus explicit `produces`/`consumes` labels, because a
  deduplicated tactic-NAME sequence was measured to be enumeration rather
  than strategy: it drops which sub-object to act on and which stage is the
  provenance-bearing endpoint. `target` and `why` stay prose on purpose —
  the format makes the schema, references, matching, delivery and recorded
  effect testable, not the strategy itself. Matching runs on a HYBRID
  extractor (brace-balanced structure over raw command text, plus the parser
  for what the parser can see): the motivating instruction is an `aligned`
  environment `parse_latex` rejects outright, so predicates over the notation
  DAG alone would have nothing to look at. LANDMINE: the stage field naming
  the sub-object is `target`, not `on` — YAML 1.1 resolves a bare `on:` key
  to the boolean `True`; the schema rejects it by name.
  A record may NOT hardcode the `symbols` it matches (schema-rejected by name,
  same defensive shape): matching is symbol-generic via `asked_symbol_count`,
  because the shipped record's `[A, B, C]` made the same problem posed in
  `\alpha,\beta,\gamma` a non-match. Matching carries TWO metrics and shipping
  one without the other is the trap — precision was measured from the start
  while RECALL was not, and a route that silently stops matching turns a
  measured routed arm into an unrouted control that reports as noise. Both
  corpora are committed (`fixtures:` in the YAML, exercised by
  `unittests_routes.py`); every widening of the ask extractor owes a new hard
  negative that FIRES it, and a deliberate non-match belongs in `unmatched`
  with its reason rather than being tolerated silently. Required-stage reach
  is run METADATA computed from the finished ledger's ops
  (`required_stage_reach`, surfaced as `strategy_route_stages`) — never a
  gate: refusing a designation because a required stage went unreached would
  make a heuristic over instruction TEXT into authority over the ledger.
- The **stop-reason nudge** (`engine/stop_nudge.py`) is the delivered route's
  second and last moment of contact: when a run calls `set_open`, its stated
  reason is matched lexically against the stages of the routes THAT RUN was
  delivered, and on a hit the tool reply carries one advisory note quoting the
  addressing stage verbatim (through `strategy_routes.stage_line`, so the quote
  cannot drift from the block the run was given). Three live runs stopped at
  6–8 green calls claiming no elimination move existed while the delivered
  `isolate-assignments` stage refuted exactly that in the same prompt — a
  premature open is an ATTENTION failure, not an information failure, so the
  note is aimed at the one sentence where the model's attention is provably on
  the blocker. **STEERING, NEVER AUTHORITY, and the ordering is what enforces
  it**: the open outcome is committed by the ordinary path BEFORE the note is
  composed, at most one note is issued per run, a second `set_open` is accepted
  as a confirmation, and `set_result` superseding an earlier `set_open` is
  behaviour this engine already had and tested. Nothing enters the ledger, the
  oracle or replay; what fired is run metadata (`stop_nudge`) beside
  `strategy_routes`. LANDMINE, measured and counter-intuitive: **the TEXT does
  not separate the classes.** The two highest-scoring stop reasons on record
  are both cases that must not be nudged — an honest open that recites the
  route, and a FORCED open by a run that reached the correct answer and had
  two tactics refuse it — and both outscore every real positive, so any
  threshold admitting the positives admits them. What separates the forced
  ones is the REFUSAL WITNESS: a refused move or refused `set_result` with no recorded step after
  it. Positional on purpose — one recorded premature open had four refusals it
  recovered from, with eleven green calls after the last, so "any refusal in
  the run" would be the wrong rule. Three further guards, each with its own
  hard negative in `unittests_nudge.py`: a stage the run already REACHED is
  never quoted (its hard negative is a reason that RECITES the route, which
  scores higher than two of the three positives), a CONTROL stage is never
  quoted (`designate` would steer a model that just declined to designate
  toward `set_result` — the one direction that could manufacture a wrong
  answer), and a stage whose tactics record no ledger step is never quoted
  (reach is then undecidable, which is what recitation exploits). The corpus is
  the deliverable: verbatim recorded reasons plus authored negatives, each with
  its `why`, and the verdict is identical for any threshold in 3.0–6.5 —
  a round that finds itself tuning that number is being told the corpus
  changed.
- The **context-preparation stage** (`engine/context_prewarm.py`) runs one
  model call — same backend, same model — before the executor on agent cells
  (`do!` and committed agent commands; plain math cells never reach it). It
  reads the resolved instruction plus a mechanically rendered library
  manifest and returns a SELECTION: up to three skills to preload and one
  route record id. Four properties are load-bearing and each is asserted in
  `unittests_prewarm.py`, not merely intended:
  **CHOOSE, DON'T WRITE, enforced by the parser** — the reply is matched
  against the closed sets of known skill names and record ids and everything
  else in it is discarded, so no text the prewarm model authors can reach the
  executor's instructions; the stage reads the user's cell, so its reply is
  untrusted input.
  **It ADDS, never removes** — route delivery is the UNION of the lexical
  match and the selection, so a record the deterministic matcher fired on is
  delivered even when the prewarmer says `none`. The lexical extractor and
  its corpora stay the offline floor and the regression harness.
  **It fails open** — error, timeout, unusable backend or unreadable reply
  all leave the run exactly as it is with the stage off, with the reason in
  run metadata. `TOYMATH_PREWARM=off` disables it, and with it off the
  executor's initial instructions are byte-identical to the pre-stage ones.
  **Steering, never authority** — the selection is run metadata
  (`context_prewarm` in the result, alongside `strategy_routes`), never
  ledger content, never a stored or hashed string, and it gates nothing.
  LANDMINE: the stage's own timeout must NOT be expressed on the run's
  cancellation token. `wait_interruptibly` enforces a wall-clock budget by
  CANCELLING the token it is handed, so a slow preparation call would arrive
  at the executor as an already-cancelled run — the cell dying of the very
  timeout meant to keep it alive. It waits on a child token instead: the
  run's Stop propagates in, its own budget stop stays in. A second one-gate
  rule: `enabled()` is read only at the run entry point, because two gates on
  one switch is how an explicit `prewarm=True` gets silently vetoed by an
  environment variable. The prewarm is NOT a tool and must never appear in
  the model-visible tool list; its request carries an empty dispatcher, which
  is also why both backends serve it with no new entry point.
  Preloaded bodies render through `tactic_skills.render` — the same source
  `load_skill` uses, so preload and in-run load cannot drift — and a preloaded
  subject is added to `session.loaded_skills` or the registry would refuse its
  tactics. Over-budget skills are dropped WHOLE and reported; measured
  2026-08-16, `integration` renders at 14281 characters and `equations` at
  10272, so a preload budget must be sized against the library's real units.
- The **script sandbox** (`engine/script_sandbox.py`) is the third sandbox
  and stays its own process: the plot sandbox holds network and write
  grants, the TikZ renderer `--allow-env`, and neither may ever run a script
  cell. Its flags are `--quiet --no-prompt --cached-only --deny-import
  --allow-read=<cached pyodide package>` and NOTHING else (pinned by test,
  against the live process's argv too); scrubbed env, own process group,
  RLIMIT_CPU. The grant list is the boundary — hiding host objects is not
  one, and every frame from the sandbox is a hostile REQUEST: a call goes
  through `tactic_registry.invoke_agent` unchanged (a handle crosses as its
  reference; the host resolves nothing itself), and the `run_cell` reply is
  built from the kernel's records (steps read back by id, the host's own
  refusal log) — only printed text, variable names and the error text come
  from the sandbox, and claimed variable references are re-resolved. A frame
  that is not one JSON object on one line, or does not carry exactly the
  next `seq`, kills the process; so do the idle limit (engine time inside a
  call does not count), the memory watchdog and the frame cap. Steps stay,
  variables go, the next cell starts fresh (`step("s12")` rebuilds a
  handle). Stop closes the session FIRST, then kills. Nothing in the kernel
  inspects cell source. LANDMINES, each measured: Pyodide's default
  `input()` reads fd 0 — the kernel's frames — so the runner hands it EOF;
  Deno GRANTS the `import` permission by default (measured inside a cell:
  `granted`), so with `--cached-only` alone a module already in the user's
  global Deno cache would still load — `--deny-import` refuses remote
  `import()` by permission, `--cached-only` stays as the second lock, and
  the runner's own `npm:pyodide` specifier is not governed by it; RLIMIT_CPU is set through `/bin/sh -c 'ulimit -t'` because
  `preexec_fn` is unsafe in a threaded kernel, and Pyodide's start-up alone
  costs about 2 s of CPU (parallel wasm compile); a 1 GB `bytearray`
  succeeds inside wasm, so the watchdog reads the child's resident size
  from the OS (libproc on macOS, procfs on Linux, `ps` last) — no `psutil`
  dependency; a forged `done` cannot be told from the runner's, so before
  each cell the host requires the process to be quiet, and frames a cell
  sent after its done are never served when caught there. The limits are
  PROPOSED defaults the user has not confirmed (60 cells and 250 tactic
  calls per run, 60 per cell, 10 s idle, 1 GiB resident).
- The **script form** (`engine/script_form.py`) is the agent surface of
  every run that is not a proof: `do!`, every committed command, and each
  inline command of a composite cell. There is NO switch — no notebook
  command, no environment variable. The model sees `run_cell` and `set_open`
  (plus `plot`/`tikz` where they resolved); the run owns one `ScriptHost`
  through `CellRunner`, created for the run, wired to its cancellation and
  closed on every exit path. A machine where the sandbox cannot start REFUSES
  the cell up front with the reason and the install line; it never falls
  back. The tool form survives for exactly two uses: proof-mode runs
  (`claim`/`conclude` have no script counterpart yet — the tool prompt's byte
  pin and size cap still bind it), and the unported offline tests that drive
  `run_tactic`, which set the private `agent_do._NON_PROOF_FORM` through
  `unittests_do.tool_form_for_module` in `setUpModule` (four modules). Do not
  add a user-reachable way back. The prompt carries the core skill's
  measured sections (Core workflow, Decisions, Trust rules) rendered from
  the same SKILL.md (`tactic_skills.section_markdown`) and the do!-mode rules
  in the script dialect (`SCRIPT_DO_RULES`); a test names every rule by a
  phrase. Those core sections now sit in BOTH forms' always-on prompts, so a
  sentence added to them is paid against both pins and both 10,000-character
  caps. It lists only the core functions, plus the skill catalog: a subject's
  functions arrive with its skill. It appends the route and preload
  blocks exactly as the tool form does, so prewarm, route delivery and the
  stop nudge are unchanged; its per-run line states `problem`'s text (and
  `.rows()`/`.lhs` for a system/relation) or says it is None. A skill's
  generated interface renders as script-form signatures for a script run
  (`tactic_skills.render(..., surface='script')`, one builder:
  `tactic_registry.usage(spec, 'script')`); the SKILL.md prose is not
  rewritten. The reply after a cell is built in the kernel from the host's
  record: steps, caught refusals, the error, ONLY new or changed variables,
  the printed tail with explicit numbers when cut, a loaded skill's full text
  (from `skills_loaded`, never from printed output — the pilot discarded 7 of
  9 returned skill texts), and an accepted answer. LANDMINES, each measured:
  the registry's refusals speak the tool form (`usage: limit_evaluate EXPR
  VALUE [ASSUMING]`, `call load_skill(...)`) and tests pin them, so the host
  re-spells every refusal in `script_sandbox.script_dialect` where it builds
  the frame — the cell's exception, the refusal log and the reply then agree;
  translating only the reply would leave the cell's own `print(exc)` in the
  other dialect. Emscripten seeds the interpreter's environment with `_` = the
  runner's path, and `Deno.mainModule`/`Deno.execPath()` stay readable (not a
  boundary), so the runner clears `_` and the kernel redacts the home and
  checkout paths from all cell-originated reply text, each piece BEFORE it is
  shortened (a cut must not leave half a path). Tracing: with it on, the host
  opens one `tactic:<name>` observation per served call, nested under the
  cell's span with NO context passed by hand — the host serves a cell's
  frames on the thread that called `run_cell`, where the Agents SDK's
  function span (carried by `asyncio.to_thread`) or Codex's `tool:run_cell`
  is already current. Serving frames on any other thread would orphan them.
- Core code is fair game: when a fix belongs in the parser grammar, lexer,
  writer, comparer, or replicator, make it there rather than layering
  workarounds. After grammar changes: regenerate the tables, check
  `grep -c conflict parser.out` stays 0, and commit the regenerated
  `engine/parsetab.py` (it is tracked; `parser.out` is not).

## Two Command Systems (don't conflate)

1. `engine/cmd_*.py` rewrite commands (`mul!`, `add!`) run **during the
   notation walk**, inside expressions, auto-discovered by
   `processor.register_actions()`.
2. Notebook commands (`do!`, `int!`, `diff!`, …) are **cell prefixes**
   handled in `mathShell.exec()` before the LaTeX path, loaded from
   `commands/*.md` by `prompt_commands.load_commands()`; inline
   `{name! …}` composition is resolved by `expr_commands.ExprResolver`.
   `do!`, `model!`, `backend!`, `login!`, and `commands!`/`help!` are
   dispatcher built-ins: they live in `prompt_commands.RESERVED` (a
   `commands/*.md` file may not shadow them) and in the static lexer table,
   whose parity test must stay green.

Never give a `commands/*.md` file the same name as a registered `cmd_*`
action (e.g. `mul`) — it would silently reroute every cell containing that
command away from the fixed-point engine.

Committed notebook commands declare parser-owned `input`/`output` types in
frontmatter. `expr: true` controls whether the RESULT may be spliced;
compatible expression-producing commands may also appear inside the typed
input of a non-inline derivation command (`solve! {expand! ...}=...`). The
resolver checks the assembled glue before the outer agent runs. `derivation`
is output-only and never spliceable; command types do not create new
mathematical judgment semantics.

Every committed agent-run notebook command also passes its resolved typed
input as `chain_goal`; bare free-form `do!` does not. Both a designated result
and the last-step fallback must trace through an unbroken checked chain to that
goal. Keep this enforcement in `run_instruction`/its finalizer so the
`exec_do` and `exec_composite` paths cannot drift apart.

## Extending the Verified Tactic Layer

Do not add another function tool to `engine/agent_do.py`, another handwritten
CLI dispatch branch, or another replay lambda. The model-facing tool set must
stay constant as subject coverage grows.

For a new tactic:

1. Implement the narrow transformation in its owning module under
   `engine/tactics/`, with the standard result record and an independent
   oracle check (or `exact`). Put only genuinely cross-domain infrastructure
   in `engine/primitives.py`.
2. Add one `TacticSpec` to `engine/tactic_registry.py`: stable public name,
   stable ledger `op`, owning skill, ordered arguments, summary, and callable.
   The registry automatically supplies CLI parsing/dispatch, transforming-op
   classification, do! dispatch, discovery, and replay.
3. If the tactic consumes earlier ledger results, add its session adapter and
   replay provenance validator to that same registry entry. Persist source ids
   in the result; provenance is load-bearing, not decorative.
4. Put strategy, ordering, examples, and pitfalls in the owning domain file
   under `.claude/skills/toymath/domains/*/SKILL.md`. Do not copy exact
   signatures into Markdown: they are rendered from the registry. Create a
   new domain skill only for a coherent subject workflow, not per tactic.
5. Add primitive/oracle tests plus registry, CLI-compatibility, do! dispatcher,
   skill-gating, and replay tests as applicable. Run the full offline suite.

Keep `docs/OVERVIEW.md` as the system tour and `docs/PRIMITIVES.md` as the
trust/extension contract. They link to skills and registry discovery rather
than duplicating an exhaustive tactic manual. `python toymath_cli.py skills`,
`tactics [--skill NAME]`, and `describe TACTIC` are the generated reference.

## Running

```bash
source .venv/bin/activate            # or PYTHONPATH=. to avoid import errors

python console.py                    # console mode
jupyter notebook                     # kernel mode (install kernel_spec as name `toymath` first)
python toymath_cli.py expand "(x+1)^2" --session s.json   # agent CLI

uv pip install -r requirements.txt   # dependencies
```

## Testing

```bash
.venv/bin/python -m pytest -q                       # full suite
pytest engine/unittests.py                          # legacy core
pytest engine/unittests_frac.py                     # fractions
pytest engine/unittests_primitives.py               # verified-derivation primitives
pytest engine/unittests_do.py                       # do! endpoint (offline scripted agent)
pytest engine/unittests_tactics.py                  # registry/CLI/skill-gating surface
pytest engine/unittests_routes.py                   # strategy route records
pytest engine/unittests_nudge.py                    # stop-reason nudge
pytest engine/unittests_prewarm.py                  # context-preparation stage
pytest engine/unittests_cell_input.py               # cell readings and rendered input
pytest engine/unittests_script.py                   # script sandbox (skips without Deno/Pyodide)
pytest engine/unittests_script_form.py              # script form end to end (sandbox tests skip without it)
TOYMATH_LIVE_TESTS=1 pytest engine/unittests_do.py  # + live OpenRouter test
```

Live tests pin their own backend, model (`gpt-5.6-luna`), tracing, and
sandbox state, so a developer's `.env` cannot change what they measure; only
the provider credential comes from the environment.

`python_files` in `pyproject.toml` is an explicit allowlist: a new
`unittests_*.py` runs only once it is added there, so add it in the same
commit that creates it.

## Legacy Engine: Fixed-Point Iteration

Plain math cells flow: LaTeX → `LatexParser` → notation DAG → MathProcessor
fixed-point loop → `LatexWriter` → LaTeX.

```python
while True:
    calculator = Calculator(notation, output_notation, actions, model)
    result = calculator(expression)
    if s_equal(result, output_notation, expression, notation):
        break  # Converged
    notation, expression = output_notation, result
    output_notation = Notation()
```

Principles: transformations must be **monotonic** (no oscillation) and
**idempotent** (applying twice = applying once); nested commands process
across iterations via `chainexpr()`; each iteration builds into a fresh
notation graph — never mutate the input notation, always build into
`processor.output_notation`.

### Adding a rewrite command

Create `engine/cmd_yourname.py`:

```python
class YourCommand(object):
    arity = 1

    def exec(self, processor, sym, f):
        # f.args[1] = arguments tuple
        # build the result into processor.output_notation
        # use chainexpr() to defer nested commands to the next iteration
        pass

def create_actions():
    return {'yourname': YourCommand()}
```

## Notation Structures

| Type | Structure | Example |
|------|-----------|---------|
| INDEX | `(base, (sub, sup_l, power, sup_r))` | `x^2` → `(x, (None, None, 2, None))` |
| FACTORIAL | `(operand,)` | `n!` → `(n,)` |
| BINOM | `(upper, lower)` | `\binom{n}{k}` → `(n, k)` |
| PAIR | `(first, second)` | `(x,y)` → `(x, y)` |
| COLLECTION | `(item1, item2, ...)` | `\{(-1,2),(1,-2)\}` |
| P_LIST | `(factor1, factor2, ...)` | `xy` → `(x, y)` |
| S_LIST | `(term1, +term2, ...)` | `x+y` → `(x, +y)` |
| GROUP | `(inner,)` with `br` prop | `{x}` → `(x,)` br="{}" |
| FUNC | `(name, args)` | `\frac{a}{b}` |

## Fractions and Powers (legacy rules)

Dual-path system: numeric `\frac{1}{2}` becomes `FracValue` via the
Preprocessor and is evaluated immediately; symbolic `\frac{a}{b}` stays a
graph and is handled by rules in `cmd_mul.py`/`cmd_add.py`
(fraction × fraction, scalar × fraction, distribution, cross-multiplied
addition). Shared helpers live in `frac_utils.py`: `is_frac`,
`get_numerator`/`get_denominator`, `normalize_frac`.

Power handling (`cmd_mul.py`): `(\frac{a}{b})^n` expands to a fraction of
powers (inverted for negative `n`), `x^{-n}` → `\frac{1}{x^n}`. Negative
and zero exponents are detected by direct INDEX inspection —
`NotationParam.N` only matches positive integers, so pattern matching
cannot see them.

## Development Patterns

Unwrap GROUP/MINUS wrappers before type checks:

```python
def unwrap(notation, sym):
    f = notation.getf(sym, Notation.GROUP)
    if f: sym = f.args[0]
    f = notation.getf(sym, Notation.MINUS)
    if f: sym = f.args[0]
    return sym
```

Defer nested evaluation to the next iteration:

```python
from cmd_mul import chainexpr, Mul
nested = chainexpr(Mul.MUL, notation, plist, None)
```

Guard against re-expansion (idempotence):

```python
if notation.getf(x, Notation.INDEX) or notation.getf(y, Notation.INDEX):
    return None
```

Extract numeric values through wrappers:

```python
from processor import get_value
n = get_value(power, notation)
if isinstance(n, IntegerValue): ...
```

## Important Notes

- Symbols use name-based equality: `Symbol('x') == Symbol('x')`. Relation
  nodes all share the name `comp` — always check `f.sym.props['op']`.
- `!` is a dedicated postfix token. A bang-word becomes a command token only
  when its name is in `MathLexer.KNOWN_COMMANDS` (or is supplied by the live
  command registry); keep the static table's registry-parity test green when
  adding committed commands.
- Use a Replicator to copy expressions between notation contexts.
- Use `primitives.write_latex` for user-visible verified results and notebook
  history/backreferences. Direct `LaTexWriter` is the raw/debug spelling and
  accumulates transparent INDEX brace groups across repeated parse/write hops.
  It validates each candidate spelling against the SOURCE graph, not merely
  against the other candidate — comparing the two to each other assumes at
  least one round-trips, and that is measurably false: `LaTexWriter` spells
  `\sin 2x` as `\sin {2}x`, whose integer value repr closes the argument span,
  so the string re-reads as `sin(2) x`. It also drops delimiter-redundant
  brackets (`\sqrt{\left(x^2+1\right)}` → `\sqrt{x^2+1}`), which is safe only
  inside a `{}` slot; see the capture landmine below.
- `differentiate` re-spells a quotient's canonical denominator as a power of
  the base the INPUT wrote (`d/dx x/(x^2+1)^3` gives `(x^2+1)^4`, not a
  degree-8 polynomial). This is not the banned general `factor`: the base is
  READ off the input, never searched for, and a denominator the input did not
  write as a sum is left expanded. It runs AFTER canonicalization, so every
  cancellation has already happened (`d/dx x^2/x` is still `1`), and it is
  admitted only on the exact sparse-polynomial identity `base**k == den`.
  The result is deliberately NOT polyrat-canonical; `expand` converges it back
  and `equal_exprs` equates the spellings, so composite glue, chain linkage,
  the FTC door's re-differentiation, and replay of older ledgers are all
  unaffected (each measured, not inherited).
- LANDMINE: `diff` is the ONE binder-valued tactic whose `EXPR` argument is
  the OPERAND — every `limit_*`, `sum_*` and `integrate_*` takes the binder
  expression itself. So a model following `diff`'s rendered signature on a
  `\frac{d}{dx} X` ask calls it on `X`, and until gen 101 that correct
  invocation could never be DESIGNATED: goal closure is expression-shaped,
  and `d/dx X` restates `X` in no expression sense (`covers_goal` measured
  False for every spelling of the live cells; a run was refused five times
  with its answer sitting verified in the ledger). What closes such a goal
  is a STEP, so the rule is OP-AWARE and lives in
  `expr_commands._differentiate_establishes`, reached only from
  `_chains_to_goal`. Do NOT express it by widening `covers_goal` or
  `ledger._chain_links`: those are op-blind and feed `record_selection`,
  provenance validation and branch topology, so a body↔`d/dx` "link" there
  would change the ledger's chaining convention everywhere. And do NOT
  reach for bracket-peeling for the `\left(...\right)` spelling — the
  `\cos(x) y` capture landmine below forbids it and it is unnecessary:
  `derivative_operator_parts` peels its own operand. That reader now has
  THREE consumers (tactic, diff! inference, goal closure incl. the premise
  line) and they must stay one function, or the checked step and the
  closure claim could read the ask differently.
- The Leibniz spelling is REFUSED AT THE PARSE DOOR everywhere else.
  `parse_latex` vetoes any differential-quotient fraction — `d`, `d^n` or
  `d <expr>` over `d<var>` or `d<var>^n`, in any position, `\mathrm{d}`
  included — unless the caller passes `allow_derivative=True`. Same shape
  as the ellipsis guard beside it, and for the same reason: BOTH trust legs
  read the spelling as a literal fraction and cancel the d's, so they
  AGREED on the misreading. Measured before the veto: `rewrite_as` admitted
  `\frac{d}{dx} x^2 -> x` with an agreeing check and refused the correct
  `2x`; `expand` cancelled the d's; `substitute` wrote `\frac{d}{d(2)}`;
  and `differentiate` ITSELF returned `2` for `x + \frac{d}{dx} x^2` and
  `d` for `\frac{d^2}{dx^2} x^3`, both agreeing. The veto is NOT a fourth
  reader-consumer: it classifies nothing (no variable, no operand) and only
  refuses, which is exactly why it may be wider than the reading. Who opts
  in: the reader itself, and STRUCTURAL sites that compare or render a
  spelling without doing math on it — `_normal_form`/`same_expression`,
  `display_latex`, the integral and body readers, `cell_input` preview,
  `latex_type` (the direct tier's typed-input check trips there first),
  the claim, selection and route-matcher shape checks. Every
  `allow_ellipsis=True` site except the two ellipsis DOORS is such a site.
  The oracle legs stay on the default on purpose: an oracle that tolerated
  the spelling would evaluate the misreading and agree with it.
- LANDMINE: function application is a READING CONVENTION over a flat P_LIST,
  not a DAG node, so an argument's grouping is the ONLY thing separating
  `\cos(x) y` from `\cos x y` (which evaluate to 0.449 and 0.990 at x=0.3,
  y=0.47 — the argument captures rightward). Stripping brackets for a normal
  form therefore erased a real boundary, and `same_expression`, `_chain_links`,
  `_same_spelling` and ledger duplicate detection all read the two as one
  expression. `_GroupStripper` now re-encodes every function-argument span
  explicitly, taking the span from the oracle's own `_func_arg_span` so the
  boundary can never disagree with the leg that checks it. Sum/product
  boundaries were never affected (the writer braces composite operands itself,
  so `(a+b)c` prints `{a+b}c`). Never peel a bracket that follows a function
  head without re-asking that question.
- Use `primitives.display_latex` when rich-rendering an already-recorded LaTeX
  string. It derives display-only `*` → `\cdot` spelling behind a structural
  parse check; never rewrite the persisted ledger input/result or its hash.
- The rendered cell input (`cell_input.preview` → the `toymath.render` comm →
  `rendered_input.ts`) is kernel-authoritative on purpose: the frontend never
  parses. Two guards are load-bearing, not polish. The prose veto must stay
  *lexical* — the parser accepts `the derivative` as a product of one-letter
  symbols, so it can reject but never classify. And a rendered fragment must
  pass `primitives.same_expression` against its source: the writer silently
  drops what it cannot spell (`track! {mul! …}` comes back without the
  `track!`), and a view that says something other than what the cell runs is
  worse than no view. Anything unproven renders as its own source; keep it
  that way. Rendering swaps the editor through the public
  `InputArea.renderInput` / `showEditor`, so no
  `NotebookPanel.IContentFactory` override is involved.
- The prose scan (`cell_input.prose_segments`) finds the formulas inside an
  unescaped `do!` prompt, and answers a weaker question than the whole-cell
  reading: it *guesses fragment boundaries*. Tune it for precision — a
  formula left as prose is invisible, prose swallowed into a formula is
  glaring — and keep what a trim gives back visible as prose, so no part of a
  prompt can vanish from the view. Only commands that hand their argument to
  the agent are scanned; a plain cell or a rewrite action is one expression.
  `bare_seeds=False` drops the tier whose evidence is notation rather than a
  `\macro` (`x³−3x`); that tier finds about as much again as the macro tier
  and carries the higher risk, which is why it can be switched off alone.
  LANDMINE: the parser accepts a bare `\begin` (debris from an environment it
  cannot read) as an opaque symbol and the writer spells it back unchanged,
  so `same_expression` sees nothing wrong — `_is_debris` is what rejects it.
  Extend `PROSE_CASES` in `unittests_cell_input.py` when the scan changes; a
  heuristic without a golden corpus rots.
- Array-family nodes require matching lexer, grammar, writer, and Replicator
  dispatch. Standard non-alignment environments (`matrix`, `pmatrix`,
  `bmatrix`, `Bmatrix`, `vmatrix`, `Vmatrix`, `smallmatrix`, and `cases`)
  normalize in `MathParser.parse`; do not extend that normalization to
  alignment-bearing `array`/starred forms without preserving their preambles.
- `parser.out` is a gitignored cache; `engine/parsetab.py` is tracked —
  commit it whenever the grammar changes.
- Rewrite commands are auto-discovered via `register_actions()`; notebook
  commands via `prompt_commands.load_commands()`.
- The `do!` agent endpoint runs on a backend chosen by `backend!` /
  `TOYMATH_AGENT_BACKEND` / auto-resolution: OpenRouter needs `OPEN_ROUTER`
  in `.env` (model via `OPENROUTER_MODEL`); the experimental personal-Codex
  backend needs the `.[codex]` extra (clone-local; ToyMath is not on PyPI)
  and `login!`. Backends convert
  representation only — names, descriptions, schemas, and handlers come from
  `make_tool_bindings`, and a parity test fails if the two adapters differ.
- The `openrouter` backend is an OpenAI **chat-completions** backend whose
  default endpoint is OpenRouter; `TOYMATH_OPENAI_BASE_URL` moves it to any
  server speaking that protocol (Ollama, vLLM, a gateway), and
  `agent_config.resolve` treats that redirect as a complete configuration,
  ahead of `OPEN_ROUTER`. Only two things are OpenRouter's own: the default
  base URL, and the `provider` order block in `_run_config` — which is a
  vendor routing extension, so it is withheld from a redirected endpoint
  rather than sent as an unknown body field. LANDMINE: `resolve_endpoint`
  must never hand `OPEN_ROUTER` (or let the client read `OPENAI_API_KEY`)
  to a redirected endpoint — a `.env` holding a paid key is the normal
  case, and a generic fallback would post that credential to whatever host
  the base URL names. A redirected endpoint reads `TOYMATH_OPENAI_API_KEY`
  or gets a placeholder. Do not rename the backend to match: the name
  reaches `backend!` completion, the lexer parity test, trace metadata, and
  the ledger's provenance story.
- Cancellation is load-bearing, not polish. `DoSession.close(reason)` under
  the session lock is the ledger mutation boundary: a record that wins the
  lock commits atomically, everything later is refused. An interrupted cell
  keeps its committed steps (they still replay) and designates nothing — no
  `final_result`, no `[[n]]` backreference, only a labelled `partial_result`.
  Keep `interrupted`, `budget_exhausted`, `capability_violation`, and
  `failed` distinct in results, rendering, and traces.
- The Codex backend speaks the documented app-server JSON-RPC protocol with
  its own reader thread rather than reusing the SDK's client: that client
  answers `item/tool/call` inline on its sole reader thread, so a slow
  ToyMath callback would delay `turn/interrupt` by exactly as long as the
  callback runs. LANDMINE: never move tool dispatch onto the reader thread.
- The runtime is spawned in its own process group (`start_new_session`):
  Jupyter's Interrupt sends SIGINT to the kernel's WHOLE group
  (jupyter_client's provisioner uses killpg), and a runtime left inside it
  died on the first Stop press — the interrupted cell errored with "the
  Codex runtime closed" instead of a clean interrupted outcome, and every
  later run failed the same way. Detaching leaks nothing: stdio transport
  means kernel death closes the child's stdin and the app-server exits on
  EOF, and `close()` still terminates it explicitly.
- Codex capability containment is an accepted, bounded exception, not a
  claim: the pinned runtime (`openai-codex==0.177.3`) still exposes one
  native tool, `request_user_input`, inside a `message_user` namespace. The
  contract test captures the real outgoing tool array and compares
  namespace MEMBERS by qualified name (`message_user.request_user_input`,
  `codex.model_tool_names`), so a tool added inside an accepted namespace
  fails it like a new top-level tool. If it changes, the exception is
  re-reviewed rather than the expectation widened — the 0.144.4 → 0.177.3
  move did exactly that, and the set shrank from three (`update_plan`,
  `request_user_input`, `view_image`) to one. Never say that tool is
  disabled.
- The runtime also acts WITHOUT a model-visible tool, which the tool-set
  contract cannot see, so moving the pin includes reading
  `codex features list` and watching one thread's processes, home and
  request. Measured on 0.177.3 (the first two on 0.144.4 as well): it starts
  the user's login shell, sourcing their rc file, to snapshot it into the
  home; it installs bundled skills there and lists them in the developer
  message; and its app-server runs with analytics on. Each is pinned off in
  `CONTAINMENT_OVERRIDES` (`features.shell_snapshot`, `skills.bundled`,
  `skills.include_instructions`, `analytics.enabled`). The daemon and
  update features were measured inert on a stdio app-server (logged out,
  20 s idle: no socket, no child process) and are not pinned. LANDMINE: a
  key the runtime does not recognise is reported "… is ignored" and
  skipped, so a renamed override contains nothing while still reading like
  containment — `tools.view_image=false` was such a key; the contract test
  fails on that warning. The transport's protocol tables (refusal shapes, server
  requests, thread item types) are likewise checked against the schema the
  pinned binary generates: 0.177.3 turned the legacy approvals' `"denied"`
  into an object, so the old reply was no longer a valid one.
- LANDMINE: MCP has no global off switch in the pinned runtime, and
  `--config` overrides *merge* into the home's config rather than replacing
  it — `mcp_servers={}` looks like a kill switch and does nothing. Measured
  (0.144.4 and 0.177.3): one configured server adds `list_mcp_resources`,
  `list_mcp_resource_templates`, and `read_mcp_resource`, plus the server's
  own tools, to the model's tool array. `codex.mcp_overrides()` enumerates
  the home's servers and disables each by name; an unaddressable name is a
  hard error. Keep the contract test's populated-home case — a clean temp
  home cannot catch this.
- The Codex backend runs only on a managed ChatGPT account. `logged_in` is
  also true for the runtime's `apiKey` and `amazonBedrock` account types,
  which bill a different credential; check `status.usable`, never
  `status.logged_in`, at any gate that leads to spending.
- ToyMath owns its Codex home and marks it (`.toymath-codex-home`).
  `ensure_home` rewrites `AGENTS.md` there, so it refuses a directory it did
  not create, and `home_path()` refuses the general Codex home outright.
- LANDMINE: the home's `AGENTS.md` and the thread's `developerInstructions`
  BOTH reach the model, so only the thread may enumerate tools.
  `role_policy(names)` is the per-thread form; `role_policy()` is the durable
  one and names nothing. The tool set is per-session — `plot`/`tikz` exist
  only when the figure sandboxes resolved — while the home file is written
  once by whoever starts the kernel runtime. When it enumerated, `login!`
  (a bare `DoSession`, no figure backends) baked a seven-tool allowlist into
  a home whose threads offered nine, and the model obeyed the stricter
  instruction and refused to render a diagram. Never pass a tool list to
  `ensure_home`/`open_transport`/`runtime`: they deliberately no longer take
  one.
- `item/tool/call` is the only server-initiated request answered normally.
  Everything else in the runtime's `ServerRequest` schema — approvals,
  elicitations, `account/chatgptAuthTokens/refresh`, or an unknown method —
  fails closed in `serve_request`: the run is invalidated, and the reply is
  that method's own decline shape, or a JSON-RPC error where the only valid
  response would grant something (a token refresh returns an `accessToken`,
  which ToyMath must never hold).
- Optional Langfuse tracing of do! runs is off by default; set
  `TOYMATH_OBSERVABILITY=on` (with `LANGFUSE_PUBLIC_KEY`/
  `LANGFUSE_SECRET_KEY`/`LANGFUSE_BASE_URL`) to send one trace per run —
  agent turns, LLM generations with token usage/latency, and every trusted
  primitive call — to Langfuse. `engine/observability.py` owns the wiring
  (OpenInference instrumentor → OTEL → Langfuse). It is observability only:
  it never touches the ledger or oracle, and any Langfuse failure is
  downgraded to a warning so a derivation always runs. LANDMINE: the
  instrumentor rides the Agents-SDK tracing pipeline, so
  `agent_backends/openrouter.py`'s `build_model` keys
  `set_tracing_disabled` on `observability.instrumented()`, NOT on
  `active()`. Both directions are traps: disabling it while the
  instrumentor is attached silently emits nothing to Langfuse, and leaving
  it enabled when the instrumentor is absent (a Codex-only install with a
  live Langfuse client) ships traces to OpenAI's backend instead. Tracing
  now survives a missing instrumentor — the run span still exports — so the
  two states must stay distinct.
- Backends other than the Agents SDK trace through
  `observability.capture_context()` + `child_span()`. OTel context is
  thread-local and Codex tool callbacks run on transport worker threads, so
  a child span without the captured context starts an orphan trace rather
  than nesting. The Codex thread also pins the runtime's own telemetry
  pipeline off — a ToyMath derivation must not ship anything anywhere by
  default. That pipeline is three exporters, not one: `otel.exporter`
  (logs) and `otel.metrics_exporter` are both pinned to `"none"`, the
  latter because it defaults to `statsig`, i.e. a baked-in
  `ab.chatgpt.com` endpoint and API key in a release build. Under 0.144.4
  `app-server`'s own default kept the `analytics.enabled` gate shut as a
  second lock; 0.177.3 runs with it open (every turn's metadata reports
  `analytics_enabled: true`), so `analytics.enabled=false` is now pinned as
  ToyMath's own decision. LANDMINE: do NOT complete the
  set with `otel.trace_exporter` (or `otel.log_user_prompt`). It already
  defaults to none, and a `--config` override is SessionFlags, which
  outranks `$CODEX_HOME/config.toml` — measured, pinning it exports zero
  spans and reports nothing. That door is open on purpose: with
  `TOYMATH_OBSERVABILITY` on, `ensure_trace_export` writes an OTLP block
  into the home's own `config.toml` (atomically, and re-parsed first,
  because `mcp_overrides` fails closed on that same file) so the Langfuse
  credential never becomes a process argument. Pinning the key would
  silently disable it.
- Two measured landmines in that runtime-tracing path, both silent and
  both re-measured on 0.177.3:
  (1) the pinned runtime rejects a `traceparent` whose flags it does not
  recognise instead of ignoring the unknown bit, and this OTel SDK emits
  `03` — so `observability._plain_flags` reduces flags to `01`/`00`, or the
  runtime's spans quietly start their own trace instead of joining the run;
  (2) once its trace exporter is on, the runtime exports EVERY span it
  raises at any level (`trace_export_filter` takes any span; `RUST_LOG`
  reaches only its stderr layer), so an idle runtime buries Langfuse in
  trace-level `auth` spans — `TRACE_SAMPLER_ENV`
  (`OTEL_TRACES_SAMPLER=parentbased_always_off`) is what keeps the export
  to spans descending from a traced run.
- To research a misbehaving do! run from its Langfuse trace, invoke the
  `langfuse-research` skill (`.claude/skills/langfuse-research/SKILL.md`):
  re-run with `TOYMATH_OBSERVABILITY=on`, then pull the trace with the
  official `langfuse` CLI (`langfuse --env .env api traces get <id> --json`)
  and read the diagnostic signals. Read-only — it never touches the ledger
  or oracle.
- `do!` figures need Deno (`brew install deno`) — toggle both off with
  `TOYMATH_SANDBOX=off`. Two backends, deliberately separate processes
  with different grants (see `plot_sandbox.py`):
  - `plot` runs agent **Python** (matplotlib/seaborn/plotly) under
    Pyodide. Since the agent's code executes here and Pyodide's `js`
    bridge is gated only by Deno's flags, it gets no `--allow-env`.
    Wheels cache in `TOYMATH_WHEEL_CACHE` (default
    `~/.cache/toymath/wheels`).
  - `tikz` renders agent **TeX** to SVG via node-tikzjax, offline. No
    agent code runs there — TeX executes in a wasm engine over an
    in-memory filesystem — which is the only reason it can afford
    `--allow-sys`/`--allow-env`. Never render agent Python in it.
  Both spawn with a scrubbed env, so a widened grant still reaches no
  secrets. Figure kinds are `png`/`html`/`svg`; only `html` (plotly) needs
  the network at view time.
- Figure tools run on provider worker threads, but Jupyter display must not:
  successful figures are buffered on `DoSession` under the cancellation lock
  and rendered by `MathShell` only after `run_instruction` returns to the
  kernel thread. Failed Python/TikZ attempts never publish partial figures;
  the final failure is shown as a bounded, non-ledger notebook notice. Keep
  figure bytes out of model replies, traces, the ledger, and replay.
- LANDMINE: cell output must name its parent explicitly, never resolve it at
  send time. `MathKernel._send_cell_output` pins the execute request's
  header captured at `do_execute` entry; the streamed step log is
  `display()`ed from provider worker threads, and a worker thread resolves
  `get_parent()` through a shared last-shell-message fallback that ipykernel
  updates for EVERY shell message — including a comm handled on a kernel
  subshell WHILE the cell runs (ipykernel 7 dispatches subshell messages
  concurrently; JupyterLab runs comms over subshells by default). Measured:
  one mid-run `toymath.render`/`toymath.model` comm re-pointed the fallback,
  every later step line arrived parented to the comm message, and the
  notebook — with no cell to route it to — silently dropped the live log
  while the end-of-run table (sent from the dispatch context, whose own
  parent survives) still rendered. Do not publish cell output through bare
  `send_response`.

## Reference Reading

- `docs/PRIMITIVES.md` — the primitives, trust legs, ledger, `do!` endpoint,
  notebook/composite/direct command tiers
- `docs/NOTATION.md` — notation DAG and walking-pattern details
- `docs/OVERVIEW.md` — system tour: architecture, interfaces, repository map
- `engine/cmd_*.py` — legacy command implementations and examples
