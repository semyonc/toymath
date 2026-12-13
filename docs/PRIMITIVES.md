# Verified-derivation primitives

This document is the contract for ToyMath's agent-scoped mathematical layer.
It explains what makes a step admissible, how tactics are registered and
replayed, and how to extend the system without growing the model prompt.

For the product and interface tour, read [OVERVIEW.md](OVERVIEW.md). Exact
current tactic names and argument orders are generated from code:

```bash
python toymath_cli.py skills
python toymath_cli.py tactics [--skill NAME]
python toymath_cli.py describe TACTIC
```

## Contract

The agent decides strategy. Each primitive performs one narrow named move and
returns a JSON-able record:

```text
{ok, op, args, input, result, assumptions, check}
```

`check.status` is normally `agree`, `disagree`, `domain-differs`, or `skipped`;
pure structural rules may be `exact`. An unchecked transformation is a
regression.

The layer deliberately has no general `solve`, `simplify`, `factor`, or
autonomous `integrate`/`limit`. Smart behavior is decomposed into tactics the
agent must choose explicitly. Assumptions are recorded, not proved—for example,
division by a symbolic expression records that it is nonzero.

Never mutate an input notation graph. Transformations build fresh or cloned
graphs, then render a new LaTeX result.

## Modules and authority

| Module | Responsibility |
|---|---|
| `engine/primitives.py` | Shared parsing/writing, binder/substitution, result-record, and independent numeric-oracle infrastructure |
| `engine/tactics/*.py` | Static tactic implementations grouped by the same core/subject ownership used by the registry and skills |
| `engine/tactic_registry.py` | Single allowlist for public names, ledger operations, ordered arguments, skill ownership, CLI generation, agent invocation, replay, and source-provenance validation |
| `engine/tactic_skills.py` | Discovers committed domain skills and appends exact registry-generated interfaces when loaded, in the dialect of the run that reads them (`run_tactic` shapes or script-form signatures) |
| `engine/ledger.py` | Persists steps/claims, checks chain continuity, renders, and delegates replay to the registry |
| `engine/agent_do.py` | The do! session and its two tool sets: the script form (`run_cell`, `set_open`) for every non-proof run, and the tool form (`load_skill`/`run_tactic` plus ledger controls) that proof mode still uses; no per-tactic function tools |
| `engine/script_form.py` | The script form's prompt (rules plus a registry-generated function reference), the kernel-built reply after each cell, and the per-run `CellRunner` that owns the run's `ScriptHost` |
| `engine/script_sandbox.py` | Script cells: one sandboxed Pyodide process per run (`script_runner.mjs`, library `script_library.py`) whose every tactic call is served by `invoke_agent` |
| `toymath_cli.py` | Registry-generated positional tactic CLI plus explicit ledger/discovery commands |
| `engine/polyrat.py` | Canonical rational-function core used by algebraic primitives |

Execution authority comes only from `TacticSpec` entries. A skill can teach the
model when and how to request a tactic, but Markdown never loads Python by name
and cannot create a ledger operation.

## Progressive tactic skills

The core skill is always present and contains the trust rules plus common
algebra/checking tactics. Subject workflows are separate:

| Skill | Workflow file |
|---|---|
| core | [main ToyMath skill](../.claude/skills/toymath/SKILL.md) |
| differentiation | [differentiation](../.claude/skills/toymath/domains/differentiation/SKILL.md) |
| equations | [equations and roots](../.claude/skills/toymath/domains/equations/SKILL.md) |
| integration | [integration](../.claude/skills/toymath/domains/integration/SKILL.md) |
| limits | [limits](../.claude/skills/toymath/domains/limits/SKILL.md) |
| finite_operators | [finite sums/products](../.claude/skills/toymath/domains/finite_operators/SKILL.md) |

In the tool form (proof mode), the always-on prompt contains only core
guidance, core signatures, and one-line domain descriptions. `load_skill` adds
one domain's strategy and a tactic interface rendered from the registry.
`run_tactic(name, arguments)` accepts an ordered string list, validates it
against that registry entry, rejects tactics whose subject skill is not
loaded, and records successful transformations. The script form (every other
run, see *The script form* below) states the same gate as functions: a cell
calls `skill("limits")`, and a tactic of an unloaded skill is refused with
the call that loads it.

This is an SDK-independent simulation of progressive skills, which keeps the
OpenRouter chat-completions model path. The committed files can later be mapped
to a native sandbox skill loader without changing tactic authority.

The tool surface is also provider-independent. `make_tool_bindings(session,
form=...)` defines each model-visible tool once — name, description, JSON
schema, and handler — and a backend adapter converts that record into its own
dialect (Agents SDK function tools, or Codex app-server `dynamicTools`).
Whichever provider runs the agent, it sees the same tools — `run_cell` and
`set_open` in the script form, the seven tool-form tools in proof mode, plus
the figure tools wherever their sandboxes resolved — and only allowlisted
registry calls can append a step. A cancelled run closes the session under its lock:
steps committed before closure remain and still replay, while everything after
it is refused, so an interrupted cell can never be half-written.

## Two independent trust legs

Every transformation has two intentionally separate paths:

1. symbolic code constructs the proposed result;
2. the numeric oracle evaluates old and new expressions at reproducible sample
   points and compares their values.

The oracle must share no algebra implementation with the symbolic path. It has
its own graph evaluator, function binding, matrix arithmetic, finite
sum/product loops, derivative estimates, and limit extrapolation. Unsupported
numeric evaluation is honest ignorance, not evidence against a transformation.

That cuts both ways, so a `disagree` verdict must be backed by evidence the
oracle actually holds. `disagree` is a positive claim that two expressions
differ, and it bars the step from the ledger for good; a float evaluation whose
significant digits were consumed by cancellation cannot support it. Before
reporting a difference, the oracle measures its own numerical noise at that
sample point — how far the evaluation moves when one coordinate is nudged by a
single ULP, which the same intermediate magnitudes amplify as they amplify
round-off — and a gap that does not clear that noise leaves the point undecided
rather than accusing. Undecided points are counted (`unresolved_points`), and a
comparison where no point could resolve is `skipped`, never `disagree`.

A `domain-differs` verdict answers to the same rule. A point where exactly one
side is defined is a definedness witness, but a run that never once evaluated
both sides has not compared them, so with no common sample behind it the
comparison is `skipped` — naming the missing evidence — rather than a verdict.

Which points exist to be compared is decided before sampling, not draw by
draw. `\binom{n}{k}` and `n!` are undefined off the integers, so a variable
standing bare in such a slot is elected integer-valued and sampled there; the
check then reports `sampled_domain: integer`, and every verdict built on it
says so, because equality on the integers is a narrower claim than equality on
the reals. The election is deliberately conservative: only a bare symbol counts
as proof (`\binom{2n}{2}` elects nothing, since an integral `2n` does not make
`n` one) and a name bound by a big operator is never elected. Electing too
little only costs reach — the check falls back to sampling a superset of the
domain — while electing too much would test less than the common domain, so
the rule is chosen to make that direction unreachable rather than unlikely.

Inside that domain the oracle follows the standard conventions, because a
deviation on the *domain* is not a quiet loss of reach: it turns into a
`domain-differs` verdict, which reads as `no`. `\binom{n}{k}` is `0` when `k`
is out of range — there are no ways to choose more than everything — so
Pascal's rule and the polynomial forms of `\binom{n}{2}`, `\binom{n}{3}`
certify instead of being refused at `n = 0`. Where two standard readings
genuinely disagree the oracle refuses rather than choosing: a negative upper
index is `1` under the generalized falling-factorial convention and undefined
under the combinatorial one, so `\binom{-1}{2}` is a domain error and stays a
notation decision.

Canonical rational comparison is exact. Outside the rational fragment,
`equal_exprs` may use shared opaque atoms for conclusive canonical equality and
independent numeric sampling for probabilistic evidence. Canonical inequality
between opaque atoms is never conclusive: distinct forms may still be related
by an identity the canonicalizer does not know.

### What independence does not cover

The two legs check **transformations**. Two failure modes therefore lie outside
their reach by construction, and no amount of strengthening the oracle reduces
either — independence governs how consequences are *computed*, never what is
*assumed* or what the notation *means*.

1. **An input no step derived.** A chain can be perfect and still rest on an
   asserted starting point. There is no transformation at a premise, so there
   is nothing for a second leg to disagree with; a mis-stated premise yields a
   ledger that is honestly green and materially wrong. `Ledger.premises`
   derives these inputs and every view displays them. That is visibility, not
   prevention: a reader who skips the premise list cannot distinguish a
   derivation from a restatement.
2. **A reading both legs share.** Function application is a reading convention
   over a flat product, unknown macro names bind as variables, and
   `\frac{d}{dx}` is an operator only at the differentiation boundary. Where
   the symbolic path and the oracle read an input the same wrong way, they
   agree — correctly, under a meaning the author did not intend. The defence is
   refusing or flagging ambiguous notation at the parse boundary, not more
   independence downstream — which is what the Leibniz spelling now gets:
   every primitive except `diff` refuses it at parse time, so the
   misreading can no longer be checked green.

Both are boundaries of the method rather than defects awaiting a patch, and
both are listed under **Known boundaries** below.

Domain changes are surfaced. A value agreement on a common domain does not
erase the fact that one expression is defined where the other is not.

A recorded assumption may carry a constraint, and the oracle then samples only
inside it — strict hypotheses only, so the assumed region always has an
interior; an unsatisfiable one leaves the check `skipped` rather than agreed.
Relations get a second, independent leg: the input and output relation must be
true at exactly the same sampled points. Per-side value comparison cannot see a
wrong inequality direction, which is what that leg exists for.

## Ledger and claims

A transforming record becomes a step only when it succeeds and its `op` is a
registry entry marked transforming. Steps carry a stable id, content hash,
goal, assumptions, check, and optional `sources`.

The ledger provides:

- semantic continuity flags between consecutive results;
- accumulated assumptions;
- comments that are visible but never usable as provenance;
- structured exploration markers that name an earlier transforming step and
  explain why the agent resumed there, plus a presentation-only edge to the
  next transforming step in the same goal;
- decision records (`decide` in the core skill): the agent's stated intent
  for the moves that follow — its own words, an optional target sub-object,
  an optional declared `produces`, optional earlier decisions it builds on.
  Every later step carries the current decision's id as a tag outside the
  step hash. Coverage — what the steps under a decision actually
  established, computed from the records by the same readers designation
  uses — is rendered beside every decision (*supported by s4–s6* or
  *proposed*), so an intent no step covers never reads as checked. Replay
  validates a decision's shape and hash and then consults it for nothing;
  admission, provenance, designation and branch topology never read it;
- replay-validated final-result selections, stored separately from steps so
  selecting an earlier result remains visible after a session is reopened;
- a replay-validated run-level open outcome (`set_open` in `do!`, `open` in
  the CLI) recording, with a capped unverified reason, that a session ended
  without a certified result; it suppresses any fallback result display and
  is deliberately vocabulary-guarded: it never asserts that no solution
  exists;
- claims with open, established, or conditional verdicts;
- replay that re-invokes the registered primitive and compares the result;
- source validation for tactics that consume earlier ledger results.

`conclude` accepts only goal-owned `agree`/`exact` steps whose chain or explicit
source graph closes the claim. A relation-valued endpoint must itself be
mechanically true; an equivalent no-op rewrite cannot establish an arbitrary
relation.

A claim that states what an unknown IS (`A = 1/2`) can never be decided on its
own — asking whether `A` equals the value is the claim itself. Such a claim
closes only when the chain's endpoint is the claim, and then it closes
CONDITIONAL on that chain's first input, which is recorded as the conclusion's
premise and displayed with the verdict. The implication is one-directional and
is all that is asserted; a chain starting from a mechanically false relation, or
from the claim itself, is refused rather than closed vacuously.

Re-recording a claim whose statement matches an existing same-parent claim —
open or concluded — focuses that claim instead of minting a duplicate id, and
a repeated `conclude` replaces the closing chain (for example with one that
carries fewer assumptions). In prove mode, `set_result` also accepts the root
claim's statement and records the concluded endpoint it closes to.

An exploration marker is recorded through `comment(text, from_step=...)` in
`do!` or the explicit CLI `branch FROM_STEP REASON` control. Replay validates
that its source is an earlier transforming step in the same goal. The next
transforming step for that goal must consume the source result — modulo the
wrapper/body convention the primitives already accept in goal gating, so an
integrand-consuming tactic can resume an `\int`-shaped result — or, to
abandon the source step itself (for example when the very first checked move
was the wrong route), it may restart from that step's recorded input; the
persisted edge then carries an explicit `input` anchor and presentation
classifies the source step with its own dead route. Either way the step
persists a hash-checked marker/source edge, derived from ledger order rather
than a hidden mutable cursor. Step-to-step chain continuity uses the same
structural convention, so a linear substitution workflow presents as one
spine. A marker constrains only the run that recorded it: notebook steps
carry their session's run tag, so a run that ends with its marker still
pending leaves later cells on the shared ledger unconstrained — recording,
replay, and edge presentation all stop at the run boundary, and the
abandoned marker is shown unresolved rather than resumed by unrelated work.
Untagged steps (the CLI's session files, older ledgers) share one run and
keep the original whole-file behaviour. A marker at the end of a partial
session remains valid but visibly awaits its continuation. Legacy marker
files without the target half derive the same edge deterministically during
replay.

`set_result` appends a separate selection record containing the chosen value
and its already-validated step or claim provenance. The selection is
presentation metadata, not a transforming step. `set_open` is the matching
terminal control for a run that certifies nothing: it appends an open
outcome (a selection that selects no value) whose only content is a capped
reason naming the missing move. It is sound because it claims nothing about
the mathematics — "this session exhibits no certified result" is decidable
from the ledger itself — and a later certified selection supersedes it for
display. When a run was delivered a strategy route and its stated reason names
a blocker one of that route's stages answers, the reply to `set_open` carries
one advisory note quoting that stage verbatim. The outcome is recorded first,
by the ordinary path: the note can never bar an open, at most one is issued
per run, calling `set_open` again confirms the stop, and a run whose stated
reason came after an engine refusal is never nudged at all. What fired is run
metadata (`stop_nudge`), never ledger content. An unresolved exploration marker at an open ending is presented as
left unresolved rather than awaiting continuation. A concluded claim or the
latest selection determines the displayed spine. Markdown and notebook output
collapse each marker-classified off-spine route behind its source and reason,
while retaining every checked step in an expandable body; assumptions from a
dead route do not condition the selected final result. A run's assumptions
line is scoped like its premise report: a run that reaches the displayed
spine states the conditions of the whole chain its answer rests on, including
those of an earlier cell's steps it continued from, while a run that reaches
no chain of its own — one that ended open, was stopped, or had every call
refused — states only what its own steps recorded, rather than the shared
ledger's whole accumulated list. Case hypotheses a `cases_assemble`
discharged stay discharged in either shape. Exploration topology
remains comment-grade annotation and is deliberately distinct from future
assumption-bearing mathematical case splits. The ledger stays append-only:
checked work on an abandoned path is never deleted.

A saved notebook command also carries the mathematical expression the user
supplied as its run goal. A designated value, or an undesignated last-step
fallback, is exposed as the command's result only when an unbroken checked
chain reaches back to that expression. A disconnected designation is refused
while the agent can repair it; stopping after that refusal does not let the
same value re-enter through the fallback. Bare free-form `do!` has no inferred
mathematical goal and remains deliberately permissive at this boundary.

Rich ledger views derive one additional presentation spelling without changing
the replayable record: an agent's explicit keyboard multiplication `*` renders
as `\cdot`. The candidate is accepted only when both strings parse to the same
notation shape; invalid or non-mathematical star contexts remain verbatim.
Hashes, tactic arguments, persisted inputs/results, replay, and terse text/JSON
views continue to use the exact recorded spelling.

### Provenance-aware composition

Linearity and squeeze tactics expose an important rule: checking a value is not
the same as checking where it came from. Integration/limit assembly therefore
retrieves ordered recorded pieces, recomputes the combined result, persists the
source ids, and revalidates them during replay. Squeeze likewise requires the
recorded lower- and upper-bound limit steps.

Complete answers that are collections of associated values follow the same
rule. A solution set of points is assembled by `points_assemble` from the
recorded solution step and one recorded value step per root: every
root-to-value association is gated symbolically and then re-derived by the
independent evaluator, which is what sees the pairing. A typed collection an
agent writes out by hand is a claim about where each number came from, so it
is not admissible as a result on its own.

An answer that is several statements at once — the values of A, B and C, the
assignment satisfying a system — is assembled the same way by `system_assemble`
from one recorded `unknown = value` step per unknown. It puts the recorded
values back into the stated target, gates the outcome symbolically, and has the
independent evaluator re-derive the whole assignment by binding each unknown to
its own value. The record says the assignment satisfies the target, never that
it is the only one that does; a target that already states one of the values
verifies nothing and is refused.

The same principle governs inline notebook commands:

```text
certificate(f(g(x))) = certificate(g)
                     + certificate(f)
                     + oracle-check(the splice glue)
```

The final glue check certifies only the expression assembled from already
recorded sub-results. Composition depth does not turn prose or retyped values
into evidence.

### References

A tactic argument may name a recorded result instead of retyping it:
`@s12` (step `s12`'s result), `@s12.lhs`/`.rhs`, `@s12.row[i]`,
`@s12.piece[i]`, `@s12.term[i]` (0-based, chainable), and `@goal` (the
committed command's typed input). `engine/references.py` holds the grammar,
and `tactic_registry.invoke_agent` is the one place that resolves it: the
engine substitutes its own recorded string, so tactics and agent handlers
still receive plain strings. An argument that names a step (a `STEP`
metavar) takes `@s12` as the id `s12`. Any other `@` string is refused with
a usage message and never reaches the parser.

The selectors are existing structural readers — `_relation_parts`,
`_structural_members`, the step's persisted pieces — plus one new reader,
`term`, which is refused unless the summands add back up to the whole. They
are part of the replay contract, so their outputs are pinned by golden tests.

A step records where each referenced argument came from in two fields
outside the step hash, like `sources`: `refs` (by argument name) and
`input_ref` (when the argument that became the step's `input` was a
reference, decided by string identity). `Ledger.record` and `replay` both
re-resolve every entry and refuse a step whose argument text differs, so a
reference edited to another step, or argument text edited under an intact
reference, fails replay. A ledger without these fields replays exactly as
before. `set_result('@s27')` designates that step directly (provenance
method `reference`); a part reference is refused, and the goal gate is
unchanged. A reference is always an id: never resolve one by text linking,
because `_chain_links` is symmetric and would swap a wrapper for its body.

The ledger's chain readers read `input_ref` before any text, and use today's
text comparison only for typed input:

- a **whole** step reference is a chain edge. The goal gate walks to the
  step it names, a conclusion's consecutive steps connect through it, and a
  branch marker is resumed by citing its source. A same-text twin on a dead
  line is not the step cited, and a respelling of a cited result does not
  break the chain, because the reference is not text;
- a **part** reference (`@s3.piece[0]`, `@goal.term[1]`) is a provenance
  edge, never a chain edge. `premises()` lists its input as derived from the
  named step (`derived_from`, when that step was checked), and a goal walk
  stops there: a checked result about one piece never closes the whole;
- only the argument that became the step's `input` decides derivedness. A
  reference on another argument (`substitute`'s value, `system_assemble`'s
  `STEP` ids) leaves the input as the text readers say it is, so a typed
  target stays a stated premise.

A `@goal` reference names no ledger record, so derivedness and the marker
gate read it as typed text; only the part rule applies to it. The goal walk
stays within the run's own steps: a citation of an earlier run's step is no
predecessor, exactly as typed text with no in-run link has none.

What the reference check does and does not establish. A recorded reference
that survives `record` and `replay` is a true statement: the argument the
tactic is re-run with is, character for character, the named step's recorded
result (or the named part of it). It does not single out one step among
several whose result text is identical. A saved ledger in which a reference
is edited to name such a twin still replays as verified, and the goal walk
read from that file follows the twin. This is an accepted property: both
citations are true, every step is still re-run, and the references stay
outside the step hash so that a typed step and the same step taken by
reference keep one hash.

Notebook commands declare parser-owned `input`/`output` types in their
frontmatter. This separates two questions the older `expr: true` flag
conflated: whether a command returns a spliceable mathematical value, and
whether a whole-derivation command may consume an input containing such
values. A compatible nested input is resolved inside-out and gets the same
oracle-checked glue before the outer command runs; a top-level type mismatch
is refused. The special output type `derivation` means the checked chain is
the artifact and cannot be spliced as a value. These boundary types do not
invent new mathematical judgments—a classification such as maximum/minimum
still requires its own notation and mechanically checked tactic.

## Script cells: the sandbox bridge

A script cell is Python in which every tactic is a function returning a
handle to a recorded step. `engine/script_sandbox.py` (`ScriptHost`) runs it
in a separate Deno + Pyodide process, one per run, so variables persist
between cells; `engine/script_runner.mjs` is the Deno entry and
`engine/script_library.py` the library the cell sees. The library is sent in
the `init` frame, because the process cannot read the engine directory. The
model reaches it through the script form's `run_cell` tool (next section).

The bridge is synchronous JSON lines: fd 0 carries `init`, `cell` and
`reply` frames from the kernel; fd 1 carries the cell's requests (`call`,
`select`, `describe`, `answer`, `skill`, `note`, `ping`) and one `done`;
fd 2 only loader chatter. A request blocks the cell's Python until its
reply, so a tactic call in the middle of a cell is an ordinary call.

Trust, in the order it is enforced:

- **The grant list is the boundary.** `--quiet --no-prompt --cached-only
  --deny-import --allow-read=<the cached pyodide package>` and nothing
  else: no network, write, environment, subprocess or system grant, and
  remote `import()` denied by name because Deno grants it by default. The environment is
  scrubbed, the process has its own process group (Jupyter's Interrupt
  signals the kernel's whole group) and a CPU-time cap. It shares no
  process or grant list with the figure sandboxes. Pyodide's `js` module
  reaches every Deno API, so hiding host objects is not a boundary.
- **Every frame is a request.** A `call` is served by
  `tactic_registry.invoke_agent`, the function `run_tactic` calls, so skill
  gating, the session lock, recording, refusal accounting and the decision
  tag are one code path with the tool form. A handle crosses as its
  reference (`@s12`, `@s12.rhs`, `@goal`) and reaches that seam unchanged;
  the host resolves nothing itself. `select` and `describe` are answered by
  `references.resolve`/`references.parts`; `answer` goes to `set_result`
  with the reference. Naming a step is not forging it: an id the ledger
  does not hold is refused, and a handle whose display text was edited
  still names the recorded result.
- **The reply is the kernel's.** `run_cell` returns the steps the cell's
  requests recorded (read back from the ledger by id, with `refs` and
  `input_ref`), the host's refusal log, the designation if one was made,
  and the counts. Only the printed output, the variable names and the error
  text come from the sandbox; each variable's claimed reference is
  re-resolved, and dropped if it does not resolve.
- **Framing is checked, then the process is killed.** A line that is not one
  JSON object, is longer than 1 MiB, or does not carry exactly the next
  `seq` (a `done` too, which must also name the running cell) means the
  bridge is out of step. The idle limit (no frame while the sandbox computes;
  engine time inside a call does not count), the memory watchdog and the
  frame cap end a cell the same way. The steps recorded so far stay, the
  variables go, the reply says both, and the next cell starts a fresh
  process, where `step("s12")` rebuilds a handle. Step ids are the shared
  ledger's numbering; nothing assumes a run starts at `s1`.
- **Stop** closes the session first — `DoSession.close` is the ledger
  mutation boundary — and then kills the process group. A call that won the
  session lock is recorded; nothing later is.

What this does not establish. The sandbox's code and the cell's code share
one interpreter, so a cell can impersonate the runner: write frames by hand,
keep the library's counter in step, forge a `done`. A hand-written frame
that carries the next `seq` is served, and recorded, as an ordinary checked
step — it gains nothing a call would not. A forged `done` ends the cell in
the kernel's eyes with exactly the steps served until then; before the next
cell the host requires the process to be quiet, so frames the cell sent
after its `done` are not served when caught there. A frame that arrives
only after that check is served as a request of the next cell if it
carries the next `seq`, and kills the process otherwise — either way it is
one more request through the same seam. Model code can also read the
runner's module URL and Deno's executable path (`Deno.mainModule`,
`Deno.execPath()`), which reveal the checkout's location; nothing secret is
reachable. The runner clears Emscripten's `_` (the runner's path) from the
cell's environment, and the kernel redacts the home directory and the checkout
path (`<home>`, `<toymath>`) from every piece of cell-originated text a reply
shows — so the model's context does not carry them, though a cell can still
compute with them.

Limits, all overridable per host (`script_sandbox.Limits`). The first five
are proposed defaults, not yet confirmed:

| Limit | Default |
|---|---|
| cells per run | 60 |
| tactic calls per run (refused ones included) | 250 |
| tactic calls per cell | 60 |
| idle time between two frames | 10 s |
| resident memory (watchdog, polled every 0.1 s) | 1 GiB |
| requests of any kind per cell | 600 |
| CPU time of the process | 600 s |

The memory watchdog reads the child's resident size from the operating
system (`proc_pid_rusage` on macOS, `/proc` on Linux, `ps` otherwise);
WebAssembly's own 4 GB ceiling is too late. The CPU cap bounds a spinning
sandbox whose kernel died under it, since the process group is detached
from the kernel's.

## The script form: the agent surface

Every agent run that is not in proof mode is a script-form run: `do!`, every
committed `commands/*.md` command, and each inline command of a composite cell
(`ExprResolver` calls `run_instruction` once per command, so each gets its own
host). There is no switch — no notebook command and no environment variable
selects the form. A proof-mode run (`proof_goal`, i.e. `prove!`) is the tool
form, which stays until `claim` and `conclude` have script-form counterparts.

- **The run owns one host.** `script_form.CellRunner` creates the run's
  `ScriptHost`, wired to the run's cancellation token (Stop closes the session
  first, then kills), and `run_instruction` closes it on every exit path:
  completion, Stop, budget exhaustion, a failed or refused backend start, and
  a run the preparation stage cancelled. The process starts at the first cell.
- **No silent fallback.** Before anything is spent, a non-proof run on a
  machine where the sandbox cannot start is refused (`DoAgentError`) with the
  reason and the install instruction (`brew install deno`, then
  `deno cache npm:pyodide@<version>` once). `TOYMATH_SANDBOX=off` still means
  the figure sandboxes only. A sandbox that dies during a run says
  `UNAVAILABLE` in that cell's reply and tells the model to call `set_open`.
- **Two tools.** `run_cell` and `set_open` (plus `plot`/`tikz` where their
  sandboxes resolved); both backends convert only those bindings, and the
  adapter-parity and Codex tool-set contract tests hold for both tool sets.
  Inside a cell the ledger controls are functions: `skill(name)`,
  `note(text)`, `answer(handle)`.
- **The prompt.** In order: the script rules; the CORE functions only,
  rendered from the registry (`tactic_registry.usage(spec, 'script')`) — a
  subject's functions are refused until it is loaded, so they arrive with
  its skill instead; the core skill's measured sections (Core workflow,
  Decisions, Trust rules), rendered from the same SKILL.md the tool form
  reads (`tactic_skills.section_markdown`, its CLI paragraph left out); the
  subject-skill catalog, closing with `skill("name")`; the do!-mode rules in
  the script dialect (`script_form.SCRIPT_DO_RULES`: every rule of the tool
  form's `_DO_RULES` except the `claim` bullet, which has no meaning in a
  script run, and the one-call-per-move bullet that cells replace); the
  figure rules when those tools exist; then the route block and the
  preloaded skill block, rendered and appended exactly as the tool form
  appends them — so prewarm, route delivery and the stop-reason nudge are
  unchanged in meaning. A test names every measured rule by an identifying
  phrase, so a trim cannot drop one silently. One line varies per run: what
  `problem` is — the goal's text, and for a system or a relation the
  selectors that reach its parts (`problem.rows()`, `.lhs`/`.rhs`), or, in a
  bare `do!`, that `problem` is None. A skill's generated interface section
  is written as script-form signatures wherever a script run reads it
  (preloaded, or loaded mid-run), and it ends the skill's text, so no
  subject function is unreachable; its SKILL.md prose is the same text in
  both forms, and the rules say how to read its call-by-name examples. Both
  forms' always-on payloads (prompt plus tool schemas) are pinned in
  `unittests_prewarm` and held under 10,000 characters: 8,800 for the
  script form against 9,971 for the tool form.
- **The reply is the kernel's.** After each cell the model reads, built from
  `ScriptHost.run_cell`'s record: the steps the cell recorded (read back by
  id), the refusals it caught, the error that stopped it, the variables it
  created or changed (not the ones it left alone; a fresh process starts an
  empty baseline), the tail of what it printed — with the numbers when it was
  cut ("the last 4000 of 5011 characters") — the full text of a skill it
  loaded, and an accepted answer. A skill's text never depends on the printed
  path: it is rendered from `skills_loaded`, whatever the cell did with
  `skill()`'s return value.
- **Refusals speak the script form.** The registry's refusals stay worded
  for the tool form (tests pin them); the host re-spells each one as it
  turns it into the frame the cell receives (`script_sandbox.script_dialect`):
  `call skill('limits') first`, `call it as limit_evaluate(expr, value,
  assuming=None)`, `answer designates ...`. The cell's exception, the host's
  refusal log and the reply all carry the same text. Nothing is auto-loaded.
- **Every tactic call is traced.** With tracing on, the host opens one
  observation per served tactic call (`tactic:<name>`: the arguments as they
  crossed the bridge, references unresolved, and the step's reference and
  check or the refusal as the cell received it), nested under the cell's
  span. No context is passed by hand: the host serves a cell's frames on the
  thread that called `run_cell`, and that thread's tracing context already
  is the cell's span — the Agents SDK attaches its function span and
  `asyncio.to_thread` carries it over; the Codex backend opens
  `tool:run_cell` as current on its transport worker thread. Observability
  only, failures downgraded, and nothing is opened with tracing off.
- **Unchanged.** `chain_goal`, `finalize_session`, the last-step fallback,
  figure buffering and the cancellation outcomes are the same code in both
  forms; a script run's result adds `form: "script"` and `script` (cells,
  tactic calls, refusals, start-up time, a per-cell log).

The tool form remains reachable in two ways only: a proof-mode run, and the
existing offline tests that drive `run_tactic` through scripted backends,
which set the private `agent_do._NON_PROOF_FORM` for their module through
`unittests_do.tool_form_for_module` instead of being ported. `run_instruction`
also takes an internal `form=` override; nothing a notebook can reach sets it.

## Mathematical representation

The parser produces a notation DAG rather than a conventional syntax tree.
Important verified-layer behaviors include:

- `polyrat.py` canonicalizes the rational fragment using sparse polynomials
  and rational functions;
- comma-separated equations/inequalities form a relation collection rather
  than one comparison with a comma-valued right side; one-column `\cases`
  is also recognized as a system, and whole-system substitution/apply merge
  independently checked per-relation steps;
- finite escaped-brace collections and exactly two parenthesized items are
  first-class `COLLECTION` and ordered `PAIR` nodes, so complete values such
  as `\{(-1,2),(1,-2)\}` survive parse/write, graph replication, normal-form
  comparison, and notebook `[[n]]` history; they deliberately have no set
  algebra or scalar numeric-oracle meaning, while bare `x,y` remains the
  existing command/system `C_LIST`. Because the oracle cannot sample such a
  value, selecting one as the final result relies on structural identity with
  a recorded step result — the same comparison the ledger uses to validate the
  selection — so item order is significant and never rearranged;
- maximal non-fragment subtrees become opaque atoms so rational algebra can
  still combine coefficients around `sin`, `ln`, integrals, and other forms;
- indexed big operators consume their scoped bodies as one atom; free-symbol
  discovery and substitution respect lexical binders;
- postfix factorial and `\binom{n}{k}` are first-class notation nodes rather
  than command-shaped symbols; the independent oracle evaluates closed cases
  only on their nonnegative-integer domain, while symbolic algebra keeps them
  as opaque atoms;
- numeral-subscript names such as `C_{1}` are atomic variables in both trust
  legs, and their positive integer powers enter the same canonical atom power
  as repeated multiplication;
- standard `matrix`, `pmatrix`, `bmatrix`, `Bmatrix`, `vmatrix`, `Vmatrix`,
  and `smallmatrix` environments normalize at the shared parser boundary;
  the delimiter-bearing forms remain dedicated matrix nodes, so vertical-bar
  matrices are never confused with scalar absolute value;
- matrix-valued factor runs become ordered noncommutative word atoms, while
  scalar factors remain commutative;
- absolute value, floor, and ceiling are bracket *operators*, not grouping:
  `|x+1|`, `\lfloor x \rfloor`, and `\lceil x \rceil` (bare, `\left`-sized, or
  in the `\lvert`/`\rvert` spelling) stay opaque atoms for symbolic algebra
  while the independent oracle computes the real `|·|`, floor, and ceiling,
  so `\lfloor x+1 \rfloor = \lfloor x \rfloor + 1` is checkable and
  `\lfloor x \rfloor = x` is refused with a witness;
- rule-built derivatives pass through checked canonical algebra before being
  recorded; if removing zero-multiplied domain-bearing terms widens the
  written domain, the step remains visibly `domain-differs` rather than being
  presented as unconditional cleanup;
- rational powers of positive plain-variable bases have a limited Puiseux
  fold; composite bases remain opaque because identities such as
  `(x^2)^(1/2)=|x|` are domain-sensitive;
- a function head followed by a bracketed argument carrying a power —
  `\cos(x)^{2}` — reads as the power of the APPLICATION and normalizes
  to the powered-head spelling `\cos^{2}(x)` at the parse boundary, so
  the numeric and symbolic legs cannot read the spelling apart; write
  `\cos(x^{2})` when the power belongs inside the argument;
- ellipsis tokens have no semantics and are rejected except by the explicit
  finite-sum/product interpretation tactics, which record continuation as an
  assumption;
- big-operator bound variables are integer-valued by the semantics of
  `\sum`/`\prod`: the closed-form tactics check agent proposals by literal
  accumulation at several integer bounds and record the integer domain as an
  assumption, while general equality checking never silently integer-samples
  a free variable.

See [NOTATION.md](NOTATION.md) for graph shapes and `AGENTS.md` for parser,
writer, comparer, and replicator landmines.

## Known boundaries

- **The premise boundary.** A derivation is checked relative to its inputs, so
  an input no step produced is unverified by construction. A run that asserts
  an identity and then transforms it correctly records every step as agreeing:
  the checks are sound, the assumptions are honest, and the conclusion can
  still be false because its starting point was. This is observed behaviour,
  not a hypothetical — a proposal that types a coefficient identity instead of
  deriving it, with a sign wrong in the typing, produces a fully checked chain
  ending at a wrong answer, and the recorded assembly agrees because it
  verifies values against the *stated* target. `Ledger.premises` lists such
  inputs in every view; a claim closed from one carries the
  `derived-from-premise` shape and stays conditional on it. A run's own
  premise report covers only the steps that run recorded — a run that
  recorded no result-bearing step stated nothing, rather than inheriting
  every earlier cell's givens from the shared ledger. An input the session
  itself already produced is not counted as an assertion: when a step's input
  is a structural member of an earlier *checked* result — a row of a comma
  system, a conjunct of a `\land` conjunction — it is reported as retyped
  from that step rather than as a stated premise. That relabelling is
  provenance, decided from the notation alone with no oracle and no value
  equality, so a fabricated row that merely *resembles* a checked one still
  counts against the boundary. It is listed, never hidden. A designated
  result that records no claim currently gets no equivalent marking, and a
  premise containing free variables cannot be refuted by evaluation. Prefer a
  derivation whose premises are the problem statement alone.
- Partial multivariate common factors may remain uncancelled, although exact
  cross-multiplication keeps equality checking sound.
- Moving an inequality by a symbolic factor requires the agent to state the
  case as a strict hypothesis; the tactic records it, derives the direction
  from it, and refuses when it does not pin the factor's sign. Cases are
  separate steps, not one branching record: there is no case-split branch
  topology yet, so a claim whose chain mixes mutually exclusive hypotheses is
  refused and such hypotheses are displayed as alternatives, never as one
  condition.
- Rewrite defaults to the first matching subterm; the optional `at` argument
  (target subterm LaTeX or 1-based match index) selects among several
  matches, and a failed selection lists the available positions. Match
  positions count each visible subterm once and include the numeric
  perfect-power variants of the lemma pattern.
- Absolute value, floor, and ceiling are sound bracket operators with real
  oracle evaluation, but their grammar/table coverage is intentionally
  narrow.
- A definite integral closes only through `integrate_definite`, which
  consumes a recorded antiderivative step, substitutes both bounds itself,
  and is checked by independent quadrature over the integrand; continuity
  on the interval is recorded, not proved, and an interior domain break
  makes the quadrature leg refuse. A symbolic bound is sampled by that
  leg as a parameter. A chain rooted
  at the bare integrand — or the bare body of any value-bearing binder,
  such as a limit — is never accepted as the bounded expression's value.
- An integrand singular at one finite endpoint — or an integral with
  one infinite bound — closes through `integrate_improper`, the
  definitional door: the integral is read as the limit of its
  truncated integrals, consuming a recorded truncated
  `integrate_definite` step (the improper bound replaced by a fresh
  variable) and a recorded limit of that evaluation (one-sided from
  inside at a singular bound; at ±infinity for an infinite one). The
  definitional reading and half-open continuity are recorded, not
  proved; the independent leg re-integrates the integrand over a
  graded truncation ladder — cumulative decade slabs, each rung adding
  one graded slab, so a feature of scale one near the finite bound stays
  resolved at deep rungs — and extrapolates, refusing only past its
  own measured residual, with genuinely-huge growth saturating to
  infinity inside the quadrature so an exponentially decaying
  integrand stays evaluable at deep truncation points. A ladder that
  does not settle certifies nothing — a refusal is never evidence of
  divergence, and a divergent integral has no finite limit step to
  cite in the first place. Interior singularities and doubly-infinite
  intervals still have no closing tactic.
- An INDEFINITE by-parts chain terminates through
  `integrate_by_parts_close`, which folds the recorded value of a
  by-parts step's remaining integral back into that step: `u v - ∫v du`
  becomes `u v - (that value)`. It cites two ledger steps — the
  `integrate_by_parts` step being closed and the step establishing its
  remainder — and re-derives the split from u and dv rather than reading
  a recorded `u v` back. The link between them is mechanical equality of
  the two integrands, not of their spellings, so a remainder reached
  through `integrate_rewrite` still counts; the folded result is then
  checked as an antiderivative of the original integrand in its own
  right, by the same independent central-difference leg. Constants of
  integration do not accumulate: each fold absorbs the one riding on the
  value it consumes and emits exactly one, and a trailing symbol that is
  free in the integrand is a parameter, never absorbed. Nested splits
  close innermost first. Reduction-shaped results (a remaining integral
  carrying a coefficient) have no fold yet.
- Integration by parts extends over a definite or improper interval
  through `integrate_by_parts_definite`, assembled from recorded
  pieces: an antiderivative of dv (re-verified by differentiation),
  the two boundary limits of u·v cited as recorded limit steps, and
  the recorded value of the remaining integral over the same bounds.
  The power rule accepts a var-free symbolic exponent (recording the
  exponent != -1), `limit_evaluate` accepts an `assuming` parameter
  domain that both restricts the oracle's sampling and is recorded,
  and a small named known-integral catalog (`integrate_known`,
  currently Euler's reflection integral with var-free coefficients
  carried) closes the remaining integrals no elementary antiderivative
  reaches. Every such record states that convergence at sampled
  parameters is evidence, not proof, over the stated domain.
- A parameterized reduction formula is stated by `integrate_reduction`:
  one integral family related to itself at an integer parameter shift,
  with the coefficient proposed by the agent. The structural fence —
  same bounds and variable verbatim, the right integrand mechanically
  equal to the left integrand at the shifted parameter — means the
  step can state a recurrence and nothing else; it is not an
  integral-equality oracle. Both sides are evaluated by truncation
  quadrature at parameter values sampled inside the stated `assuming`
  domain; agreement is evidence about the sampled region, not a proof,
  and the record says so. The continental hyperbolic
  spellings `\operatorname{ch}`, `\operatorname{sh}`,
  `\operatorname{th}`, `\operatorname{cth}` normalize to
  `\cosh`/`\sinh`/`\tanh`/`\coth` at the lexer; other `\operatorname`
  names are unchanged.
- A limit whose body contains a variable-bound definite integral is
  checkable: the limit tactics' approach oracle evaluates such an
  integral by graded quadrature (and l'Hôpital's form gate samples
  through it, with the FTC bound rule differentiating it). This
  evaluator belongs to the limits oracle leg only — general equality
  checking deliberately does not gain it, so a definite integral's own
  value still closes only through the integration tactics, never
  through a sampled proposal.
- In the other direction, `differentiate` closes the derivative of a
  variable-bound definite integral through the FTC bound rule
  (`f(b(x)) b'(x) - f(a(x)) a'(x)`), recording continuity of the integrand
  between the bounds; the check leg evaluates the integral as a function
  by quadrature and central-differences it. An integrand that itself
  depends on the differentiation variable is refused — differentiation
  under the integral sign is not in the rule set — as is an unevaluated
  indefinite integral, which the derivative rules never reach across. The
  Leibniz operator spelling `\frac{d}{d x} (...)` is a reading convention
  with exactly three consumers — the `differentiate` tactic, diff! variable
  inference, and goal closure — not a notation node. Elsewhere it is
  REFUSED at the parse door rather than read as an ordinary fraction:
  `equal?`, `rewrite_as`, `expand` and every other primitive decline the
  spelling and name `diff`, the one door that reads it, while structural
  readers (chain linkage, claims, the rendered cell) still tolerate it. The
  veto is wider than the reading — nested, higher-order (`\frac{d^2}{dx^2}`)
  and `\mathrm{d}` spellings are refused too, and `diff` refuses what its
  reader cannot peel — because a refusal classifies nothing. What `diff`
  reads is the first-order prefix and differential-in-numerator forms,
  upright `\mathrm{d}` included.
- Goal closure is the third of those consumers because a command asked in
  Leibniz notation is answered by a step, not by an expression. `diff` is
  the one binder-valued tactic whose argument is the OPERAND rather than the
  binder expression, so a model following its signature calls it on the
  integral, and no expression predicate can see that the recorded input is
  what the requested `d/dx` wraps. A `differentiate` step closes such a goal
  when its recorded variable is the operator's and its operand covers the
  goal's operand — nothing looser: the wrong variable, a chain rooted off
  the operand, the bare integrand of a definite integral, and a
  second-derivative ask all stay disconnected. It admits a step; it checks
  no arithmetic, and the step it admits was already checked by the oracle.
  All three consumers call the same reader, so what the tactic
  differentiated and what the goal asked for cannot be read differently.
- Matrix arithmetic is literal-only and cell-wise: the named tactics add,
  scale, multiply (ordered, exactly two factors), transpose, and take 2x2
  determinants of written-out matrices, delegating each cell to checked
  scalar algebra and verifying cell placement against an independent
  whole-matrix numeric comparison. Symbolic matrix declarations, inverses,
  row operations, and larger determinants have no tactic; multiplying both
  sides of a relation by a matrix-valued expression records invertibility
  (not the scalar `!= 0`), and dividing by one is refused.
- Alignment-bearing `array` and starred matrix environments are not accepted;
  supporting them requires notation and writer metadata for their alignment
  preambles rather than silently discarding presentation semantics.
- Relation systems parse and support whole-system substitution and uniform
  both-sides operations, but there is no autonomous elimination, row-combine,
  or general linear-system solver.
- Quadratic root finding returns complete rational roots; irrational and
  complex roots remain outside the executable equation tactics. Point
  assembly completes those roots into `\{(x_1,y_1),...\}` only from recorded
  steps: it associates values with roots and checks each association, but it
  finds no roots, evaluates nothing on its own, and has no collection
  algebra.
- Infinite sums/products enter only through the definitional
  partial-sums rewrite (value = limit of partial sums, if it exists);
  ellipsis and infinite bounds never become sampled ring variables.
- Convergence certification is comparison-only and absolute: the recorded
  step is a bound relation against a geometric or p-series tail, with
  domination recorded as a spot-checked assumption. There is no
  divergence or conditional-convergence test; a refusal is never
  evidence of divergence.
- Numeric oracle `skipped` means the checker lacks evidence. It must never be
  presented as a counterexample or a successful verification. A skipped step
  is still recorded, and every view marks it unchecked. Two shapes are
  therefore audited rather than tolerated: a check that skips on input the
  oracle CAN evaluate (a dead leg — `substitute`'s check could not evaluate
  `x -> x+1` at any draw until the variable was sampled), and a symbolic walk
  that records a result it could not read instead of refusing (the product
  rule once differentiated across an integral sign that was not the head
  factor). Where the oracle genuinely cannot reach — an unevaluated integral
  inside a larger expression — the step stays honest ignorance.

## Adding or changing a tactic

The extension workflow is intentionally centralized:

1. Implement the narrow tactic and its independent check in the owning
   module under `engine/tactics/`. Put only genuinely cross-domain
   infrastructure in `engine/primitives.py`.
2. Add one `TacticSpec` in `engine/tactic_registry.py` with public name,
   stable ledger `op`, owning skill, arguments, summary, callable, and whether
   it transforms.
3. For a tactic that consumes recorded steps, add its session adapter and
   replay provenance validator to the same registry entry and persist source
   ids in the result.
4. Update only the owning domain `SKILL.md` with strategy, tactic ordering,
   examples, and pitfalls. Exact signatures are generated; do not copy a
   command table into prose.
5. Add focused primitive/oracle tests and registry/CLI/do!/replay tests. Keep
   the runtime-tool-count and prompt-size regression tests green.
6. Run the full offline suite. Grammar changes additionally require regenerated
   `engine/parsetab.py` and zero conflicts in `parser.out`.

Do not add a function tool to `agent_do.py`, a handwritten CLI branch, a
`TRANSFORMING_OPS` entry, or a replay lambda. Those are all derived from the
registry. Add a new skill only when tactics form a coherent subject workflow;
one skill per tactic defeats progressive disclosure.

The public descriptions stay intentionally layered:

- `OVERVIEW.md`: interfaces and system tour;
- this file: trust and extension contract;
- domain skills: strategy and examples;
- registry-generated CLI discovery: exact current tactic interface.
