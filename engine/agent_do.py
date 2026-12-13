#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
agent_do.py - the `do!` agent endpoint for the Jupyter kernel.

A natural-language instruction goes in; a verified derivation comes out.
The LLM is an untrusted planner: it can only *call* the trusted primitives,
and only those tool executions append ledger steps. A hallucinated step
cannot enter the artifact - the rendered cell is the ledger, not the
model's prose.

This module owns the parts that are true of every provider: the session,
the prompt, the canonical tool bindings, cancellation, and the finalizer
that assembles a run's result. Which provider actually runs the loop lives
behind `agent_backends` (OpenRouter through the OpenAI Agents SDK today).

The always-on instructions are small; subject workflows are committed
SKILL.md files loaded progressively through a stable tactic dispatcher.
"""
import contextlib
import inspect
import json
import os
import re
import threading

import agent_config
import cell_input
import context_prewarm
import observability
import primitives
import references
import stop_nudge
import strategy_routes
import tactic_registry
import decisions
import tactic_skills
from agent_backends import base as agent_base
from agent_backends.base import (AgentBudget, AgentRequest, CancellationToken,
                                 DoAgentError, ToolBinding, ToolDispatcher,
                                 USER, wait_interruptibly)
from agent_backends.openrouter import DEFAULT_MAX_TURNS
from tactics import core as core_tactics
from ledger import Ledger, TRANSFORMING_OPS

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # pragma: no cover - dotenv ships with the kernel env
    pass

_SKILL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    '.claude', 'skills', 'toymath', 'SKILL.md')

# DoAgentError is defined with the backend seam (both layers raise it) and
# re-exported here: `except agent_do.DoAgentError` remains the caller's
# contract.
__all__ = ['DoAgentError', 'DoSession', 'build_prompt', 'make_api',
           'make_tool_bindings', 'make_tools', 'run_instruction',
           'finalize_session']


class SessionClosed(ValueError):
    """The run was cancelled: this session accepts no further mutations.

    A ValueError subclass so every existing tool-level `except ValueError`
    degrades into an ordinary refusal rather than an exception escaping
    into the agent loop.
    """


# ---------------------------------------------------------------------------
# prompt: SKILL.md adapted for tool calling
# ---------------------------------------------------------------------------

_TOOL_PREAMBLE = """## Invocation inside do!

The core tactic skill is already loaded. For a subject workflow, call
`load_skill` first; the loaded skill gives the exact interface. Call
`run_tactic` with a tactic name and an ordered list of string arguments.
Successful transformations land in the notebook ledger and render
immediately.
"""

_DO_RULES = """
## do! mode

- Work strictly step by step: plan the next move, call the tool, read the
  record, and feed its result verbatim into the next call.
- Load only the subject skills this derivation needs, each when its
  boundary is reached.
- When the goal is reached, call set_result once with an established ledger
  value, then stop calling tools and answer in one short sentence. A detached
  value after transforming steps is refused; query-only values are explicitly
  unverified.
- The notebook renders the verified chain, claims, assumptions, figures, and
  final value from the ledger itself. Never restate ledger steps, retype
  results, draw markdown tables, or write image links in your final answer -
  it is displayed as plain text commentary only.
- If a tactic refuses or its check disagrees, change strategy. Never present
  an unverified result as the answer.
- Confirm equation candidates with substitute plus evaluate when cheap.
- Use `claim` only for a relation you intend to establish as true, never for
  an equation whose solutions you are seeking. Ordinary calculations and
  root-finding should stay as tactic steps followed by `set_result`.
- Use comment only for short strategy annotations in plain text. When
  abandoning a recorded path and resuming from an earlier result, pass that
  exact step id as from_step, then feed that source result verbatim to the
  next tactic. To abandon a recorded step ITSELF (e.g. the very first move
  went the wrong way), pass that step id as from_step and restart the next
  tactic from that step's recorded input. This records an exploration edge,
  never mathematical case data or provenance. Pass from_step ONLY when the
  very next tactic resumes there; ordinary notes and summaries must omit
  it. Do not put scratch work in notes.
- If every applicable route is exhausted and no ledger value certifiably
  answers the instruction, call set_open once with a short reason naming
  the exact missing move and what you tried, with formulas in $...$, then
  stop. Open records that
  THIS session certified nothing - it never means no solution exists.
  Never dress the last step up as the answer instead.
"""

_PLOT_RULES = """
## Plotting (optional)

A `plot` tool runs self-contained Python in an isolated sandbox and shows
the figures inline, marked as unverified illustration. Use it only when a
picture genuinely helps (shape of a function, roots, area under a curve).
You translate LaTeX to Python yourself. Plots are never ledger steps - if
plotting fails, continue the derivation without it.

- matplotlib and seaborn render as static images. numpy, pandas, scipy and
  sympy are importable; import what you use, label axes, and add a legend
  for multiple curves.
- plotly renders as an interactive figure: build it and leave it in a
  variable (`fig = go.Figure(...)`). Do not call `fig.show()`, and do not
  call `fig.write_image()` - static export needs a binary that is not
  available here. An interactive figure needs a network connection when
  the notebook is reopened later, so prefer matplotlib when the figure
  must keep working offline.
- The code runs through `exec`, so top-level `await` is a syntax error.
  Never call `micropip.install` yourself: your imports are installed for
  you before the code runs.
- Redrawing a figure you already drew? Pass its `figure` id as `replaces`,
  or the cell shows both the draft and the correction.
"""

_TIKZ_RULES = """
## TikZ figures (optional)

A `tikz` tool renders a TeX/TikZ document to a figure, shown inline and
marked as unverified illustration. Prefer it over `plot` for anything
diagrammatic - commutative diagrams, geometry, number lines, labelled
constructions - and whenever the labels should be set in real math type:
you pass LaTeX straight through instead of translating it to Python.

Pass preamble then body: any `\\usepackage{...}` lines, then
`\\begin{document}`, one `tikzpicture` or `tikzcd`, then `\\end{document}`.
Omit `\\documentclass` - the engine supplies its own, and a second one is a
hard TeX error. Available packages: pgfplots, tikz-cd, circuitikz, chemfig,
tikz-3dplot, amsmath, amssymb, array; use `tikz-cd` and a `tikzcd`
environment for commutative diagrams. Reach for `plot` instead when the
picture is driven by computed data. TikZ figures are never ledger steps; a
failed render hands you the TeX log, so fix the source or continue without
the figure.
"""

_PROVE_RULES = """
## prove! mode

The harness has already recorded the requested statement as root claim
`ROOT_CLAIM`.
Every transforming step and comment is tagged with that goal. A value is not
a proof: when the checked chain reaches the claim, call `conclude` with
`ROOT_CLAIM` and the ordered step ids that form the closing chain, then call
`set_result`.
If no available tactic closes the claim, leave it OPEN and give only a short
description of the missing move. Never bridge the gap with prose.
Re-stating the statement with `claim` re-focuses `ROOT_CLAIM` (it never
mints a duplicate), and a repeated `conclude` may replace the closing chain
with a better one (e.g. fewer assumptions). `set_result` takes the
concluded endpoint, or the claim statement itself which maps to it.
"""

_FALLBACK_SKILL = """# ToyMath verified derivations

You are the strategist; toymath is the mechanical checker. Never do
algebra in your head when a primitive can do it verified. Every tool
returns one JSON record; `check.status: "agree"` means an independent
numeric oracle confirmed the step. There is deliberately no `solve`,
`simplify`, or autonomous `integrate`: drive the derivation move by move,
feeding each step's `result` verbatim into the next call. Surface recorded
assumptions; results are
"mechanically checked", not "proved".
"""


def build_prompt(skill_path=_SKILL_PATH, plotting=False, prove_mode=False,
                 proof_claim_id='c1', tikz=False, routes=(), preload='',
                 preloaded=()):
    """Build the small always-on core prompt and skill catalog.

    `routes` are the strategy-route records whose shape matcher fired on this
    run's instruction. They are appended CONDITIONALLY, so they cost zero
    always-on characters — but they are not free: a matching run spends the
    rendered block's context. Delivery happens here, in the initial developer
    instructions, rather than behind `load_skill`, because a route meant to
    prevent a premature open outcome cannot depend on the agent already having
    made the right discovery call.

    `preload` is the subject-skill block a prewarm selection asked for,
    already rendered through the same progressive renderer `load_skill` uses.
    Conditional in exactly the same sense: with no selection the returned
    prompt is byte-identical to the one this function has always built.
    """
    try:
        if os.path.abspath(skill_path) == os.path.abspath(_SKILL_PATH):
            text = tactic_skills.render('core')
        else:
            with open(skill_path, 'r', encoding='utf-8') as fh:
                text = fh.read()
    except (OSError, ValueError):
        text = _FALLBACK_SKILL
        interface = tactic_skills.interface_markdown('core')
        if interface:
            text += '\n\n' + interface
    if text.startswith('---'):
        end = text.find('\n---', 3)
        if end != -1:
            text = text[end + len('\n---'):].lstrip('\n')
    replaced = re.sub(r'## Invocation.*?(?=\n## )', _TOOL_PREAMBLE, text,
                      count=1, flags=re.S)
    if replaced == text:
        replaced = text.rstrip() + '\n\n' + _TOOL_PREAMBLE
    text = (replaced.rstrip() + '\n\n'
            + tactic_skills.catalog_markdown() + '\n' + _DO_RULES)
    if plotting:
        text += _PLOT_RULES
    if tikz:
        text += _TIKZ_RULES
    if prove_mode:
        text += _PROVE_RULES.replace('ROOT_CLAIM', proof_claim_id)
    # The route block names the subjects its stages need; a preloaded subject
    # is already there, so it is dropped from that line rather than costing
    # the executor a `load_skill` call that answers "already loaded".
    route_block = strategy_routes.render(routes, loaded=preloaded)
    if route_block:
        text += '\n' + route_block
    if preload:
        text += '\n' + preload
    return text


# ---------------------------------------------------------------------------
# tool layer
# ---------------------------------------------------------------------------

class DoSession(object):
    """Shared state of one do! run: the ledger the steps land in, the
    streaming callbacks, the figure backends, and step-range bookkeeping.

    The lock is also the cancellation boundary. `close(reason)` takes it and
    marks the session shut; a mutation that acquired it first commits
    atomically, and every later record, comment, claim, conclusion, result
    selection, and figure is refused. So an interrupted cell can never be
    half-written, and nothing the abandoned worker does afterwards lands in
    the notebook.
    """

    def __init__(self, ledger=None, on_step=None, on_plot=None,
                 plot_backend=None, tikz_backend=None):
        self.ledger = ledger if ledger is not None else Ledger()
        self.on_step = on_step
        self.on_plot = on_plot
        self.plot_backend = plot_backend
        self.tikz_backend = tikz_backend
        self.start = len(self.ledger.steps)
        # This run's ledger tag: branch markers are run-scoped, so an
        # earlier cell's abandoned marker can never block or re-route the
        # steps this session records.
        self.run = self.ledger.next_run()
        self.selection_start = len(self.ledger.selections)
        self.result_override = None
        self.result_provenance = None
        self.result_selection = None
        self.open_selection = None
        #: strategy-route records delivered to this run's initial developer
        #: instructions. Read ONLY by the stop-reason nudge, which quotes one
        #: of their stages back when a `set_open` reason names a blocker a
        #: stage answers. Steering, exactly as the records themselves are.
        self.delivered_routes = ()
        #: the one nudge this run may issue, once issued
        self.stop_nudge = None
        #: why no nudge was issued, when `set_open` was called and none was
        self.nudge_suppressed = None
        # Progress-versus-refusal marks. A refusal "in the way" is a refused
        # move with NO recorded step after it - measured: the recorded forced
        # open had two refusals immediately before its `set_open`, while the
        # premature ones had none at all, and a run that hits a refusal and
        # recovers from it (eleven green calls after) is not blocked.
        self._activity = 0
        self._last_refusal = 0
        self._last_progress = 0
        #: the decision record the next steps serve, or None. Set by
        #: `decide`, read only to TAG later records; never consulted by
        #: admission, designation or replay (see `decisions.py`).
        self.current_decision = None
        #: refused calls counted under each decision — run metadata for the
        #: coverage line, never ledger content
        self._decision_refusals = {}
        self.current_goal = None
        self.chain_goal = None
        #: a bare cell's one formula, when it has exactly one. Read ONLY by
        #: the last-step fallback, never by designation or by any tactic: it
        #: is a hint about the instruction, not a requirement on the run.
        self.implicit_goal = None
        self.proof_claim_id = None
        self.claim_start = len(self.ledger.claims)
        self.loaded_skills = {'core'}
        # Figures are cell output, but tool callbacks run on provider worker
        # threads. Keep an ordered, run-local copy so the notebook can render
        # them after the provider returns, on the kernel thread. They remain
        # illustrations only: none of this enters the ledger or replay.
        self._figure_events = []
        #: ids are issued per session, so a `replaces` can only ever name a
        #: figure from the run that is speaking
        self._figure_seq = 0
        self.closed = False
        self.close_reason = None
        # the SDK executes sync tools on a thread pool, so parallel tool
        # calls hit the ledger concurrently - serialize the appends
        self._lock = threading.RLock()

    # -- cancellation boundary --------------------------------------------
    def close(self, reason=USER):
        """Shut the session to further mutation. Idempotent; returns True
        only for the call that closed it."""
        with self._lock:
            if self.closed:
                return False
            self.closed = True
            self.close_reason = reason or USER
            return True

    def _refuse(self):
        raise SessionClosed(
            f'this run was stopped ({self.close_reason}); the session is '
            'closed and the steps already recorded are final')

    def deliver_figure(self, caption, figures, replaces=None):
        """Accept one successful figure, or refuse it because the run is over.

        A figure is cell output, so it needs the same boundary the ledger
        has. The durable-for-this-run copy is what the notebook renders on
        its kernel thread; `on_plot` remains an optional best-effort streaming
        seam for non-notebook callers.

        Returns `{'id', 'replaced'}` for an accepted figure, or False when
        the run is over.

        `replaces` supersedes an earlier figure IN PLACE, keeping its
        position, so a corrected render shows once where the first one
        appeared instead of the cell carrying both. Measured: a model whose
        own post-processing failed re-rendered the same number line and the
        notebook showed it twice. An id this run never issued is not
        something the figure should die of - the picture rendered - so it is
        appended and reported instead. Ids are per session: `replaces` can
        reach no other run's figures. Streaming cannot be unsent, so a
        replacement streams too; the buffer is the authoritative copy.
        """
        figures = [dict(figure) for figure in (figures or [])
                   if isinstance(figure, dict)]
        if not figures:
            return False
        with self._lock:
            if self.closed:
                return False
            self._figure_seq += 1
            event = {'status': 'ok', 'kind': 'figure',
                     'id': f'f{self._figure_seq}',
                     'caption': str(caption or ''), 'figures': figures}
            index = self._figure_position(replaces)
            replaced = None
            if index is None:
                self._figure_events.append(event)
            else:
                replaced = self._figure_events[index]['id']
                self._figure_events[index] = event
            if self.on_plot is not None:
                try:
                    self.on_plot(caption, [dict(figure)
                                           for figure in figures])
                except Exception:
                    # Streaming is optional UI only. The buffered copy still
                    # reaches the caller, so a display-handler fault may not
                    # turn a successfully rendered plot into a tool failure.
                    pass
            return {'id': event['id'], 'replaced': replaced}

    def _figure_position(self, figure_id):
        """Where a delivered figure of this run sits, or None. Caller holds
        the lock. Only successful figures have ids; a failure notice is not
        something a later render supersedes by id."""
        figure_id = (figure_id or '').strip()
        if not figure_id:
            return None
        return next((index for index, event
                     in enumerate(self._figure_events)
                     if event.get('id') == figure_id), None)

    def record_figure_failure(self, kind, caption, error):
        """Keep one failed render attempt for an end-of-run notebook notice.

        The model still receives the error in-band and may repair it. A later
        successful figure supersedes this notice; a final failed attempt is
        shown to the user instead of disappearing behind the tool protocol.
        """
        with self._lock:
            if self.closed:
                return False
            self._figure_events.append({
                'status': 'error', 'kind': str(kind or 'figure'),
                'caption': str(caption or ''), 'error': str(error or '')})
            return True

    def figure_events(self):
        """A detached snapshot of this run's local illustration events."""
        with self._lock:
            events = []
            for event in self._figure_events:
                copy = dict(event)
                if 'figures' in copy:
                    copy['figures'] = [dict(figure)
                                       for figure in copy['figures']]
                events.append(copy)
            return events

    @contextlib.contextmanager
    def _mutate(self):
        """Hold the ledger boundary for one mutation, or refuse it."""
        with self._lock:
            if self.closed:
                self._refuse()
            yield

    def record(self, result):
        """Ledger a successful transforming result; always return the
        (possibly step-annotated) record."""
        if result.get('ok') is False:
            # a refused move: the engine declined to do what was asked
            self.note_refusal()
        if result.get('ok') and result.get('op') in TRANSFORMING_OPS:
            with self._lock:
                if self.closed:
                    refused = dict(result)
                    refused['ok'] = False
                    refused['cancelled'] = True
                    refused['error'] = (
                        f'this run was stopped ({self.close_reason}); no '
                        'further step was recorded')
                    return refused
                try:
                    step = self.ledger.record(
                        result, goal=self.current_goal, run=self.run,
                        decision=self.current_decision)
                except ValueError as exc:
                    refused = dict(result)
                    refused['ok'] = False
                    refused['error'] = str(exc)
                    self.note_refusal()
                    return refused
                result = dict(result)
                result['step'] = {'id': step['id'], 'hash': step['hash']}
                self._activity += 1
                self._last_progress = self._activity
                if self.on_step is not None:
                    self.on_step(step)
        return result

    # -- progress versus refusal ------------------------------------------
    def note_refusal(self):
        """Mark that a move or a designation was refused.

        Called for every tactic result the engine handed back refused and
        for every refused `set_result`. Deliberately NOT called for the
        dispatcher's own bookkeeping refusals (an unloaded skill, an unknown
        tactic name, a malformed argument list): those name their own repair
        and stand between the agent and nothing. Narrative controls
        (`comment`, `claim`, `conclude`) are out for the same reason - they
        refuse the shape of the account, not a mathematical move, and the one
        recorded run whose `conclude` was refused had refused tactics beside
        it anyway.
        """
        with self._lock:
            self._activity += 1
            self._last_refusal = self._activity
            if self.current_decision is not None:
                self._decision_refusals[self.current_decision] = (
                    self._decision_refusals.get(self.current_decision, 0)
                    + 1)

    def refusal_in_the_way(self):
        """True when a refused move stands between the work and the stop.

        The discriminator between a FORCED open (closure was mechanically
        impossible, and pressing such a run to continue is pure harm) and a
        premature one. Deliberately positional: a refusal the run recovered
        from - a recorded step landed after it - is not in the way.
        """
        with self._lock:
            return self._last_refusal > self._last_progress

    def consider_stop_nudge(self, reason):
        """At most one advisory retrieval per run, over delivered routes only.

        Returns the rendered nudge text, or '' with `nudge_suppressed` set to
        why there is none. Never raises, never records, and never affects the
        open outcome, which is already committed by the time this runs.
        """
        with self._lock:
            if self.stop_nudge is not None:
                self.nudge_suppressed = 'already-nudged'
                return ''
            if not self.delivered_routes:
                self.nudge_suppressed = 'no-route'
                return ''
        if self.refusal_in_the_way():
            with self._lock:
                self.nudge_suppressed = 'refusal-in-the-way'
            return ''
        ops = [step.get('op') for step in self.new_steps()]
        try:
            found = stop_nudge.retrieve(reason, self.delivered_routes, ops)
            text = stop_nudge.render(found)
        except Exception:
            # steering must never be able to take a derivation down
            found, text = None, ''
        with self._lock:
            if found is None or not text:
                self.nudge_suppressed = 'no-match'
                return ''
            self.nudge_suppressed = None
            self.stop_nudge = dict(found.metadata(),
                                   steps_at=len(self.ledger.steps),
                                   confirmed=False)
            return text

    def nudge_metadata(self):
        """What the nudge did this run - descriptive run metadata only.

        Always present, like the route metadata beside it, so a later reading
        can tell an absent nudge from a suppressed one and a delivered one
        from an ignored one.
        """
        with self._lock:
            if self.stop_nudge is None:
                return {'fired': False, 'suppressed': self.nudge_suppressed}
            record = dict(self.stop_nudge)
            confirmed = record.pop('confirmed', False)
            steps_at = record.pop('steps_at', 0)
            if self.result_override is not None:
                response = 'designated'
            elif confirmed:
                response = 'confirmed'
            elif len(self.ledger.steps) > steps_at:
                response = 'continued'
            else:
                response = 'none'
            record.update(fired=True, suppressed=None, response=response)
            return record

    def new_steps(self):
        return self.ledger.steps[self.start:]

    def new_claims(self):
        return self.ledger.claims[self.claim_start:]

    def new_selections(self):
        return self.ledger.selections[self.selection_start:]

    def claim(self, statement, parent=None, root=False):
        """Record and focus a claim. Root claims govern prove-mode output."""
        with self._mutate():
            claim = self.ledger.record_claim(statement, parent=parent)
            self.current_goal = claim['id']
            # Only the harness-created prove! claim governs final output.
            # A plain do! subclaim may remain open without converting the
            # whole calculation into prove mode.
            if root:
                self.proof_claim_id = claim['id']
        return claim

    def conclude(self, claim_id, step_ids):
        """Close a claim and return focus to its parent, if any."""
        with self._mutate():
            claim = self.ledger.conclude(claim_id, step_ids)
            self.current_goal = claim.get('parent') or claim['id']
        return claim

    def comment(self, text, from_step=None):
        """Append a narrative note or structured branch marker and stream it."""
        with self._mutate():
            if from_step:
                pending = self.ledger._pending_branch(self.current_goal,
                                                      self.run)
                if pending is not None and from_step == pending['id']:
                    # the note annotates the pending marker itself — the
                    # agent meant a plain comment, not a second marker
                    # (markers do not stack); live agents hit this shape
                    step = self.ledger.record_comment(
                        text, goal=self.current_goal, run=self.run,
                        decision=self.current_decision)
                else:
                    step = self.ledger.record_branch(
                        from_step, text, goal=self.current_goal,
                        run=self.run, decision=self.current_decision)
            else:
                step = self.ledger.record_comment(
                    text, goal=self.current_goal, run=self.run,
                    decision=self.current_decision)
            if self.on_step is not None:
                self.on_step(step)
        return step

    def decide(self, args):
        """Open a decision: record the agent's stated intent and tag the
        steps that follow with it. Annotation only — see `decisions.py`."""
        with self._mutate():
            step = self.ledger.record_decision(
                args, goal=self.current_goal, run=self.run)
            self.current_decision = step['id']
            if self.on_step is not None:
                self.on_step(step)
        return step

    def set_open(self, reason):
        """Record a replay-validated run-level OPEN outcome.

        Sound because it claims nothing about the mathematics: "this
        session exhibits no certified result" is ledger-decidable.  The
        vocabulary is deliberately the claim layer's "open" — never a
        statement that no solution exists."""
        reason = (reason or '').strip()
        if not reason:
            raise ValueError(
                'set_open needs a short reason naming the exact missing '
                'move')
        if self.result_override is not None:
            raise ValueError(
                'this run already designated a certified result; the '
                'outcome is not open')
        if self.open_selection is not None:
            if self.stop_nudge is None:
                raise ValueError(
                    f'open outcome already recorded '
                    f'({self.open_selection["id"]}); stop, or continue only '
                    'to certify a result')
            # This run was nudged to confirm the stop or continue. Confirming
            # is the answer the nudge asked for, so it is accepted as it
            # stands - refusing it would make an advisory question feel like
            # a demand. Nothing new is recorded: the outcome already is, and
            # a second selection would double-report one decision.
            with self._mutate():
                self.stop_nudge['confirmed'] = True
            return self.open_selection
        if self.proof_claim_id is not None:
            root = self.ledger.get_claim(self.proof_claim_id)
            if root is not None and root.get('verdict') != 'open':
                raise ValueError(
                    f'root claim {self.proof_claim_id} is concluded; call '
                    'set_result with its endpoint')
        with self._mutate():
            selection = self.ledger.record_open(
                _cap_prove_summary(reason), goal=self.current_goal)
            self.open_selection = selection
        return selection

    def root_statement_endpoint(self, expr):
        """Map a retyped root-claim statement to its concluded endpoint.

        Agents naturally restate the proved claim when designating the
        final result; the selection machinery records endpoint values, so
        accept the statement spelling and answer with the endpoint its
        conclusion closes to. Returns None when the run has no concluded
        root claim or ``expr`` is not that claim's statement."""
        if self.proof_claim_id is None:
            return None
        claim = self.ledger.get_claim(self.proof_claim_id)
        if claim is None or claim.get('verdict') == 'open':
            return None
        endpoint = (claim.get('conclusion') or {}).get('endpoint')
        if not endpoint:
            return None
        statement = claim.get('statement') or ''
        if expr == statement:
            return endpoint
        try:
            if primitives.same_expression(statement, expr):
                return endpoint
        except Exception:
            pass
        return None

    def designate_result(self, expr):
        """Select a chainable value without letting the agent invent a
        detached conclusion.

        A ledger result is provenance even when it came from an earlier
        step or an earlier run sharing this ledger.  Harmless formatting
        and algebraic presentation changes are admitted only through the
        independent equality checker.  Query-only runs have no transforming
        result to select, so their value remains usable but is explicitly
        labelled unverified.
        """
        if self.proof_claim_id is not None:
            claim = self.ledger.get_claim(self.proof_claim_id)
            if claim is None or claim.get('verdict') == 'open':
                return None
            endpoint = (claim.get('conclusion') or {}).get('endpoint')
            if endpoint and (expr == endpoint or _equivalent(expr, endpoint)):
                return {
                    'status': claim['verdict'], 'source': 'claim',
                    'claim': claim['id'],
                    'steps': claim['conclusion']['steps'],
                    'method': claim['conclusion']['closure'],
                }
            return None
        with self._lock:
            steps = list(self.ledger.steps)
            # notes are not transforming steps: a comment-only run still
            # counts as query-only
            has_new_steps = any(s.get('result') is not None
                                for s in steps[self.start:])
        for step in reversed(steps):
            established = step.get('result')
            if not established:
                continue
            if expr == established:
                return {
                    'status': 'verified', 'source': 'ledger',
                    'step': step['id'], 'method': 'exact-result',
                }
            # Structural identity first, exactly as the ledger validates the
            # selection this is about to create. It is strictly stronger
            # evidence than numeric agreement, and it is the only reading
            # available for a typed result the scalar oracle refuses to
            # sample (a point collection, a pair).
            try:
                if primitives.same_expression(expr, established):
                    return {
                        'status': 'verified', 'source': 'ledger',
                        'step': step['id'], 'method': 'same-expression',
                    }
            except Exception:
                pass
            try:
                eq = core_tactics.equal_exprs(expr, established)
            except Exception:
                continue
            if eq.get('ok') and eq.get('verdict') == 'yes':
                return {
                    'status': 'verified', 'source': 'ledger',
                    'step': step['id'],
                    'method': eq.get('method', 'equal?'),
                }
        if not has_new_steps:
            return {
                'status': 'unverified', 'source': 'query-only',
                'reason': 'no transforming step was recorded in this run',
            }
        return None


def _closed_reply(op, session):
    """A refusal for a non-ledger tool reached after the run was stopped."""
    return json.dumps({
        'ok': False, 'op': op, 'cancelled': True,
        'error': f'this run was stopped ({session.close_reason})',
    }, ensure_ascii=False)


_DISCONNECTED_RESULT = (
    'the last checked step is not connected to the requested expression; '
    'feed recorded results forward verbatim and designate a step that '
    'continues the derivation')


def _reaches_chain_goal(session, provenance, steps=None):
    """Whether result provenance closes the run's requested expression.

    A plain ``do!`` run has no requested mathematical expression, while a
    concluded claim supplies its own closure evidence.  Every other
    value-producing command must carry an unbroken checked chain from the
    expression the user supplied.

    SHARED BY TWO CALL SITES with different provenance shapes: `set_result`
    admission, where the claim leg is live (prove! mode with a chain_goal
    also set), and the last-step fallback, where it is structurally dead
    (that provenance is built with ``source: 'ledger'``).  A bare run's
    guard is deliberately NOT expressed here — see `_reaches_implicit_goal`,
    which the fallback consults on its own.  Widening this predicate would
    move the claim leg too.
    """
    if session.chain_goal is None or provenance.get('source') == 'claim':
        return True
    from expr_commands import _chains_to_goal
    return _chains_to_goal(
        session.new_steps() if steps is None else steps,
        provenance.get('step'), session.chain_goal)


_BARE_DISCONNECTED = (
    'the last checked step is not connected to %s, the expression this cell '
    'asked about; it is checked work about something else — designate a step '
    'that continues the derivation, or record an open outcome')


def _reaches_implicit_goal(session, steps, step_id):
    """Whether a BARE run's fallback step answers the cell's own formula.

    A committed command supplies a `chain_goal` and its fallback must close
    it.  A bare `do!` cell supplies no goal, so the harness has been free to
    hand back whichever step happened to be last — and that guess is what
    presented the INTEGRAND `x^2 e^x` as the value of `\\int x^2 e^x dx`,
    labelled verified, because the model's last move was to check its own
    work by differentiating (measured; the same run under a committed
    command was already refused as disconnected).

    Applies to the FALLBACK only.  An explicit `set_result` on a bare run is
    the model affirmatively designating during free-form exploration and
    stays unguarded; this is the harness guessing, and only the guess needs
    a reason to believe its answer is about the question.

    Two conditions, and the second is what makes the first safe to use:

    1.  The instruction holds exactly ONE formula (`cell_input.sole_formula`).
        Zero or several, and there is no implicit goal.
    2.  Some step of this run CORROBORATES that formula by chaining to it.
        The extractor guesses fragment boundaries, so a wrong guess must
        cost nothing: an uncorroborated goal is treated as no goal, leaving
        today's behaviour.  Measured on this repository's own notebooks —
        the stray `n \\gt 1` picked out of an unreadable `aligned` block is
        corroborated by nothing, and a chain rooted at one SIDE of a
        `show that A = B` cell does not cover the equation either, so both
        keep the fallback they have today rather than losing it to a
        boundary error.
    """
    if session.chain_goal is not None or session.implicit_goal is None:
        return True
    from expr_commands import _chains_to_goal
    goal = session.implicit_goal
    if not any(_chains_to_goal(steps, s['id'], goal) for s in steps):
        return True                     # no evidence the goal is the real ask
    return _chains_to_goal(steps, step_id, goal)


def _with_figure_id(reply, delivery, replaces):
    """Tell the model which figure it just drew, and what it superseded.

    The id is what a later corrected render passes back as `replaces`, so
    the notebook shows one figure instead of a retry's duplicate. A
    `replaces` naming nothing in this run is reported rather than failed:
    the figure did render, and dropping it over a bookkeeping mistake would
    lose the picture the user asked for.
    """
    if not isinstance(delivery, dict):
        return reply
    reply['figure'] = delivery['id']
    if delivery['replaced']:
        reply['replaced'] = delivery['replaced']
    elif (replaces or '').strip():
        reply['note'] = (f"no figure {str(replaces).strip()!r} in this run; "
                         'shown as a new figure')
    return reply


def _equivalent(left, right):
    try:
        if primitives.same_expression(left, right):
            return True
    except Exception:
        pass
    try:
        rec = core_tactics.equal_exprs(left, right)
    except Exception:
        return False
    return rec.get('ok') and rec.get('verdict') == 'yes'


def make_api(session):
    """Return the stable runtime API plus generated direct test adapters.

    Only the stable control/dispatcher functions are exposed to the model by
    make_tools. The generated tactic-name adapters preserve the plain-Python
    test API without creating model-visible schemas.
    """

    def load_skill(skill: str) -> str:
        """Load one subject tactic skill before using its tactics.

        Args:
            skill: catalog subject, common subject alias, or exact tactic
                name whose owning subject should be loaded.
        """
        try:
            subject = tactic_skills.resolve(skill)
            content = tactic_skills.render(subject)
        except ValueError as exc:
            return f'Cannot load skill: {exc}'

        if subject in session.loaded_skills:
            return f'Skill {subject!r} is already loaded.'
        session.loaded_skills.add(subject)
        routed = ('' if subject == skill
                  else f' (resolved from {skill!r})')
        return f'Loaded skill {subject!r}{routed}.\n\n{content}'

    def run_tactic(tactic: str, arguments: list[str]) -> str:
        """Run one tactic from a loaded skill and return its checked record.

        Args:
            tactic: exact tactic name from a loaded skill.
            arguments: ordered string arguments shown by that skill.
        """
        result = tactic_registry.invoke_agent(tactic, arguments, session)
        return json.dumps(result, ensure_ascii=False, default=str)

    def comment(text: str, from_step: str = '') -> str:
        """Add a short unverified strategy note or exploration marker.

        Args:
            text: one or two short plain-text sentences; no scratch work.
            from_step: earlier transforming step id to resume from, or empty
                for an ordinary note. The next tactic must consume that
                source result — or, to abandon that step itself, its
                recorded input; this never supplies mathematical provenance.
        """
        try:
            step = session.comment(text, from_step=from_step or None)
        except ValueError as exc:
            return json.dumps({'ok': False,
                               'op': 'branch' if from_step else 'comment',
                               'error': str(exc)}, ensure_ascii=False)
        reply = {'ok': True, 'op': step['op'], 'id': step['id']}
        if step['op'] == 'branch':
            reply['from'] = step['args']['from']
        elif from_step:
            reply['hint'] = ('from_step named the pending marker; recorded '
                             'as a plain note — markers do not stack')
        if len(text) > 400:
            reply['hint'] = 'keep comments to one or two short sentences'
        return json.dumps(reply, ensure_ascii=False)

    def claim(statement: str, parent: str = '') -> str:
        """Record and focus a relation that will be established as true.

        Args:
            statement: LaTeX proposition, not an equation merely to solve.
            parent: parent claim id, or empty for none.
        """
        try:
            record = session.claim(statement, parent=parent or None)
        except ValueError as exc:
            return json.dumps({'ok': False, 'op': 'claim',
                               'error': str(exc)}, ensure_ascii=False)
        return json.dumps({'ok': True, 'op': 'claim', **record},
                          ensure_ascii=False)

    def conclude(claim_id: str, step_ids: list[str]) -> str:
        """Mechanically close a claim from an ordered checked chain.

        Args:
            claim_id: claim id such as c1.
            step_ids: ordered transforming step ids forming the closure.
        """
        try:
            record = session.conclude(claim_id, step_ids)
        except ValueError as exc:
            return json.dumps({'ok': False, 'op': 'conclude',
                               'claim': claim_id, 'error': str(exc)},
                              ensure_ascii=False)
        return json.dumps({'ok': True, 'op': 'conclude', 'claim': record},
                          ensure_ascii=False)

    def set_result(expr: str) -> str:
        """Designate the established value that later notebook cells use.

        Args:
            expr: LaTeX expression or relation already established in the
                shared ledger.
        """
        cited = None
        if references.is_reference(expr):
            # `@s27` names the step itself: no spelling to match, so the
            # selection cites that step directly. The goal gate below runs
            # unchanged. A prove-mode run designates only its concluded
            # claim's endpoint, so there the cited text goes down the
            # ordinary path and the claim gate decides.
            try:
                with session._lock:
                    steps = list(session.ledger.steps)
                cited = references.cited_result(expr, steps)
            except references.RefusedReference as exc:
                session.note_refusal()
                return json.dumps({'ok': False, 'op': 'set_result',
                                   'error': str(exc)}, ensure_ascii=False)
            expr = cited['result']
        try:
            primitives.parse_latex(expr, allow_derivative=True)
        except primitives.PrimitiveError as exc:
            session.note_refusal()
            return json.dumps({'ok': False, 'op': 'set_result',
                               'error': str(exc)}, ensure_ascii=False)
        mapped = session.root_statement_endpoint(expr)
        if mapped is not None:
            expr = mapped
        if cited is not None and session.proof_claim_id is None:
            provenance = {'status': 'verified', 'source': 'ledger',
                          'step': cited['id'], 'method': 'reference'}
        else:
            provenance = session.designate_result(expr)
        if provenance is not None and not _reaches_chain_goal(
                session, provenance):
            # Admission mirrors the command closure gate: any saved command
            # will refuse a final value whose
            # step is not connected to the requested expression by a
            # checked chain — refuse it HERE, while the agent can still
            # repair (live: a retyped final spelling severed the chain
            # and the run only learned after it had ended)
            session.note_refusal()
            return json.dumps({'ok': False, 'op': 'set_result',
                               'error': (
                'value is established but its step is not connected to '
                'the requested expression by a checked chain; select the '
                'result of a step that continues the derivation (feed '
                'recorded results forward verbatim instead of retyping '
                'them)')}, ensure_ascii=False)
        if provenance is None:
            if session.proof_claim_id is not None:
                root = session.ledger.get_claim(session.proof_claim_id)
                if root is None or root.get('verdict') == 'open':
                    error = ('root claim is still open; call conclude with '
                             'a mechanically checked closing chain first')
                else:
                    endpoint = ((root.get('conclusion') or {})
                                .get('endpoint'))
                    error = ('value is not the endpoint of the concluded '
                             f'root claim {session.proof_claim_id}; call '
                             f'set_result with its endpoint {endpoint!r}')
            else:
                error = ('value is not mechanically equivalent to any '
                         'result in the shared ledger; use a tactic to '
                         'establish it or select an earlier ledger result')
            session.note_refusal()
            return json.dumps({'ok': False, 'op': 'set_result',
                               'error': error}, ensure_ascii=False)
        try:
            with session._mutate():
                session.result_selection = session.ledger.record_selection(
                    expr, provenance, goal=session.current_goal)
        except ValueError as exc:
            session.note_refusal()
            return json.dumps({'ok': False, 'op': 'set_result',
                               'error': str(exc)}, ensure_ascii=False)
        session.result_override = expr
        session.result_provenance = provenance
        return json.dumps({'ok': True, 'op': 'set_result', 'result': expr,
                           'provenance': provenance,
                           'selection': session.result_selection['id']},
                          ensure_ascii=False)

    def set_open(reason: str) -> str:
        """Record that this run ends OPEN: no certified result.

        Only for exhausted routes — never a substitute for trying the
        applicable tactics, and never a claim that no solution exists.

        Args:
            reason: one or two short sentences naming the exact missing
                move and what was tried; wrap each formula in $...$ so
                the notebook renders it.
        """
        already_open = session.open_selection is not None
        try:
            selection = session.set_open(reason)
        except ValueError as exc:
            return json.dumps({'ok': False, 'op': 'set_open',
                               'error': str(exc)}, ensure_ascii=False)
        reply = {'ok': True, 'op': 'set_open', 'outcome': 'open',
                 'selection': selection['id']}
        if already_open:
            # the second call of a nudged run: the stop stands as recorded
            reply['confirmed'] = True
            return json.dumps(reply, ensure_ascii=False)
        # The outcome is committed above, by the ordinary path, BEFORE this
        # runs: the nudge is a note riding the reply and can never bar an
        # open. At most one per run.
        nudge = session.consider_stop_nudge(reason)
        if nudge:
            reply['nudge'] = nudge
        return json.dumps(reply, ensure_ascii=False)

    def plot(code: str, caption: str, replaces: str = '') -> str:
        """Render an unverified matplotlib/seaborn/plotly illustration.

        The figure goes to the user's notebook, not back to you: this call
        answers {"ok", "plots", "figure"}, plus "error" when it failed.

        Args:
            code: self-contained Python that builds a figure.
            caption: one-line description displayed under the figure.
            replaces: the "figure" id of an earlier figure THIS RUN drew
                that this call corrects or redraws. The notebook then shows
                the corrected figure once, in the original's place, instead
                of both. Leave empty for a new figure.
        """
        if session.closed:
            return _closed_reply('plot', session)
        result = session.plot_backend.run_plot(code)
        figures = result.get('figures')
        if figures is None:  # a PNG-only backend still satisfies the seam
            figures = [{'kind': 'png', 'data': d}
                       for d in (result.get('images') or [])]
        ok = bool(result.get('ok')) and bool(figures)
        error = (result.get('error')
                 or 'the code produced no figure')[-1200:]
        accepted = (session.deliver_figure(caption, figures,
                                           replaces=replaces) if ok else
                    session.record_figure_failure('plot', caption, error))
        if not accepted and session.closed:
            return _closed_reply('plot', session)
        reply = {'ok': ok, 'plots': len(figures) if ok else 0,
                 'stdout': (result.get('stdout') or '')[-800:]}
        if not reply['ok']:
            reply['error'] = error
        return json.dumps(_with_figure_id(reply, accepted, replaces),
                          ensure_ascii=False)

    def tikz(code: str, caption: str, replaces: str = '') -> str:
        """Render an unverified TikZ illustration.

        The figure goes to the user's notebook, not back to you: this call
        answers {"ok", "plots", "figure"}, plus "error" when it failed.

        Args:
            code: preamble then body — any \\usepackage /
                \\usetikzlibrary lines, then \\begin{document}, one
                tikzpicture or tikzcd, then \\end{document}. Omit
                \\documentclass; the engine supplies it. tikz-cd is
                available, so use tikzcd for commutative diagrams.
            caption: one-line description displayed under the figure.
            replaces: the "figure" id of an earlier figure THIS RUN drew
                that this call corrects or redraws. The notebook then shows
                the corrected figure once, in the original's place, instead
                of both. Leave empty for a new figure.
        """
        if session.closed:
            return _closed_reply('tikz', session)
        result = session.tikz_backend.render(code)
        svg = result.get('svg') if result.get('ok') else None
        if svg:
            accepted = session.deliver_figure(
                caption, [{'kind': 'svg', 'data': svg}], replaces=replaces)
        else:
            error = (result.get('error')
                     or 'the source produced no figure')[-1200:]
            accepted = session.record_figure_failure('tikz', caption, error)
        if not accepted and session.closed:
            return _closed_reply('tikz', session)
        reply = {'ok': bool(svg), 'plots': 1 if svg else 0}
        if not reply['ok']:
            # keep the tail: that is where the TeX log's `!` lines are
            reply['error'] = error
        return json.dumps(_with_figure_id(reply, accepted, replaces),
                          ensure_ascii=False)

    api = {
        'load_skill': load_skill,
        'run_tactic': run_tactic,
        'comment': comment,
        'claim': claim,
        'conclude': conclude,
        'set_result': set_result,
        'set_open': set_open,
    }
    if session.plot_backend is not None:
        api['plot'] = plot
    if session.tikz_backend is not None:
        api['tikz'] = tikz

    # Internal compatibility only: generated from the registry, never exposed
    # as model tools. This keeps focused tests and embedders off private
    # primitive functions while the public runtime has one stable dispatcher.
    for spec in tactic_registry.TACTICS:
        def legacy(*args, _spec=spec):
            argv = tactic_registry.legacy_agent_arguments(_spec, args)
            result = tactic_registry.invoke_agent(
                _spec.name, argv, session, require_loaded=False)
            return json.dumps(result, ensure_ascii=False, default=str)
        api[spec.name] = legacy
    return api


# ---------------------------------------------------------------------------
# one canonical tool surface
# ---------------------------------------------------------------------------

# the stable model-visible surface, in the order the model sees it. Tactic
# growth must never grow this list: subjects arrive through load_skill and
# run_tactic.
TOOL_NAMES = ('load_skill', 'run_tactic', 'comment', 'claim', 'conclude',
              'set_result', 'set_open')
FIGURE_TOOL_NAMES = ('plot', 'tikz')

#: the two forms of a run. The TOOL form is the seven tools above, one
#: tactic per call; the SCRIPT form is Python cells in which every tactic is
#: a function returning a handle (`script_form`, `script_sandbox`). Both
#: write the ledger through `tactic_registry.invoke_agent`.
TOOL_FORM = 'tools'
SCRIPT_FORM = 'script'
FORMS = (TOOL_FORM, SCRIPT_FORM)

#: The form of every run that is not in proof mode. There is no switch: a
#: notebook cannot reach this, and no environment variable reads it. The
#: tool form survives for exactly two uses - proof-mode runs (`claim` and
#: `conclude` have no script counterpart yet), and the existing offline
#: tests that drive `run_tactic` through scripted backends, which set this
#: one attribute for their module (`unittests_do.tool_form_for_module`)
#: instead of being ported. Anything else that reads or writes it is a bug.
_NON_PROOF_FORM = SCRIPT_FORM


def _run_form(form, proof_goal):
    """The form this run runs in, or a refusal - before anything is spent.

    A proof-mode run is always the tool form. Every other run is the script
    form (`form` is an internal override, never reachable from a notebook),
    and on a machine where the script sandbox cannot start it is refused
    with the reason and how to install what is missing - there is no silent
    fallback to the tool form.
    """
    if form is not None and form not in FORMS:
        raise DoAgentError(f'unknown form {form!r}; use {TOOL_FORM!r} or '
                           f'{SCRIPT_FORM!r}')
    if proof_goal is not None:
        if form == SCRIPT_FORM:
            raise DoAgentError(
                'a proof-mode run runs only in the tool form: the script '
                'form has no claim/conclude yet')
        return TOOL_FORM
    form = _NON_PROOF_FORM if form is None else form
    if form != SCRIPT_FORM:
        return form
    import script_sandbox
    reason = script_sandbox.unavailable_reason()
    if reason is not None:
        raise DoAgentError(script_unavailable_message(reason))
    return form


def script_unavailable_message(reason):
    """The refusal an agent cell gets when the script sandbox cannot start:
    the reason, and the whole install instruction (prove! cells are not
    affected - they still run in the tool form)."""
    import script_sandbox
    return (f'this agent cell runs its derivation as Python cells in the '
            f'script sandbox, which cannot start here: {reason}. To install '
            f'it: `brew install deno`, then fetch Pyodide once with '
            f'`deno cache npm:pyodide@{script_sandbox.PYODIDE_VERSION}`. '
            f'prove! cells do not need it.')


_JSON_TYPES = {
    str: {'type': 'string'},
    list[str]: {'type': 'array', 'items': {'type': 'string'}},
}


def make_tool_bindings(session, form=None, runner=None):
    """The canonical, backend-neutral tool surface for one run.

    Every provider adapter converts *these* records - name, description,
    schema, handler - and nothing else, so the two backends cannot drift
    into showing the model different tools. The bindings close over
    `make_api(session)`; the generated tactic-name adapters in that API stay
    internal compatibility helpers and never become model-visible.

    `form` is TOOL_FORM (the seven tools; the default HERE only, for the
    compatibility helpers - `run_instruction` always passes the run's
    resolved form, which is SCRIPT_FORM unless the run is a proof) or
    SCRIPT_FORM:
    `run_cell` and `set_open`, plus the figure tools when their sandboxes
    resolved. `set_open`, `plot` and `tikz` are the same bindings in both
    forms. A script-form `runner` (`script_form.CellRunner`) is owned by the
    run that passes it; without one a runner with a fresh, not yet started
    host is made here (the sandbox process starts at the first cell).
    """
    api = make_api(session)
    if (form or TOOL_FORM) == SCRIPT_FORM:
        if runner is None:
            import script_form
            runner = script_form.CellRunner(session)
        bindings = [_binding(runner.binding_function()),
                    _binding(api['set_open'])]
    else:
        bindings = [_binding(api[name]) for name in TOOL_NAMES]
    if session.plot_backend is not None:
        bindings.append(_binding(api['plot']))
    if session.tikz_backend is not None:
        bindings.append(_binding(api['tikz']))
    return tuple(bindings)


def make_tools(session):
    """Agents SDK tools for `session` (compatibility for direct callers)."""
    from agent_backends.openrouter import function_tools
    return function_tools(ToolDispatcher(make_tool_bindings(session)))


def _binding(function):
    """Derive one binding from a handler's signature and docstring.

    The schema is generated once, here, rather than by each provider SDK:
    that is what lets a parity test assert both backends advertise the same
    tool. `unittests_do` pins it against the Agents SDK's own reading of
    these functions.
    """
    summary, argument_docs = _parse_docstring(
        function.__doc__ or '', tuple(inspect.signature(function).parameters))
    properties = {}
    for name, parameter in inspect.signature(function).parameters.items():
        spec = dict(_JSON_TYPES.get(parameter.annotation, {'type': 'string'}))
        if argument_docs.get(name):
            spec['description'] = argument_docs[name]
        spec['title'] = name.replace('_', ' ').title()
        if parameter.default is not inspect.Parameter.empty:
            spec['default'] = parameter.default
        properties[name] = spec
    schema = {
        'properties': properties,
        # strict schemas list every property as required; an argument with a
        # default is still supplied by the model, or restored by the shared
        # validator when it is omitted
        'required': list(properties),
        'title': f'{function.__name__}_args',
        'type': 'object',
        'additionalProperties': False,
    }
    return ToolBinding(name=function.__name__, description=summary,
                       input_schema=schema,
                       invoke=lambda payload: function(**payload))


_ARG_RE = re.compile(r'^(\w+):\s*(.*)$')


def _parse_docstring(text, parameters):
    """Split a Google-style docstring into (summary, {argument: text})."""
    lines = inspect.cleandoc(text).splitlines()
    start = next((i for i, line in enumerate(lines)
                  if line.strip() == 'Args:'), None)
    if start is None:
        return '\n'.join(lines).rstrip(), {}
    summary = '\n'.join(lines[:start]).rstrip()
    documented = {}
    pending = set(parameters)
    current = None
    for line in lines[start + 1:]:
        stripped = line.strip()
        if not stripped:
            continue
        match = _ARG_RE.match(stripped)
        if match is not None and match.group(1) in pending:
            current = match.group(1)
            pending.discard(current)
            documented[current] = [match.group(2)]
        elif current is not None:
            documented[current].append(stripped)
    return summary, {name: '\n'.join(parts).strip()
                     for name, parts in documented.items()}


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------

def prepare_session(ledger=None, on_step=None, on_plot=None,
                    plot_backend=None, tikz_backend=None, proof_goal=None,
                    chain_goal=None):
    """Build one run's session and, in prove! mode, its root claim."""
    if plot_backend is None:
        import plot_sandbox
        plot_backend = plot_sandbox.get_backend()
    if tikz_backend is None:
        import plot_sandbox
        tikz_backend = plot_sandbox.get_tikz_backend()
    session = DoSession(ledger=ledger, on_step=on_step, on_plot=on_plot,
                        plot_backend=plot_backend,
                        tikz_backend=tikz_backend)
    session.chain_goal = chain_goal
    if proof_goal is not None:
        try:
            session.claim(proof_goal, root=True)
        except ValueError as e:
            raise DoAgentError(f'invalid proof claim: {e}')
    return session


def resolve_backend(backend=None, model=None, model_name=None, providers=(),
                    max_turns=DEFAULT_MAX_TURNS):
    """Pick the backend for one run.

    `backend` is a ready backend object or a name. A run never fails over to
    the other provider once it has begun - a Codex limit must not silently
    create OpenRouter charges, and an OpenRouter outage must not silently
    consume a user's Codex allowance.
    """
    if backend is not None and not isinstance(backend, str):
        return backend
    if backend == agent_config.AUTO:
        # resolved once, here, before anything is spent
        backend = agent_config.resolve(backend).backend
    if backend == agent_config.CODEX:
        from agent_backends.codex import CodexBackend
        return CodexBackend(model=model_name)
    from agent_backends.openrouter import OpenRouterBackend
    return OpenRouterBackend(model=model, model_name=model_name,
                             providers=providers, max_turns=max_turns)


def _stated_premises(premises, chain_goal):
    """Premises worth naming beside the result.

    A premise that merely restates the requested expression — or a piece
    the goal itself wraps, like the integrand of the goal integral —
    names nothing the reader must grant beyond the cell they typed: the
    task is not a given (live: a one-step FTC cell reported "rests on 1
    stated premise" naming its own d/dx input). Typed coefficients and
    other genuine givens never cover the goal, so they always survive;
    with no goal to compare (plain do!), every premise stands.

    The OPERAND of a Leibniz-spelled goal is such a piece, and it needs
    the goal's one reader to be seen at all: `covers_goal` reads
    expressions, and `\\frac{d}{dx} X` restates X in no expression sense
    (measured False for every spelling of the live cells).  Once a
    `differentiate` step of the body closes such a goal, the body is the
    step's input and no step produced it — so without this the cell that
    motivated the docstring above reports its own subject as a given
    whenever the model spells `diff`'s argument the way the signature
    asks.  Same reader as the closure rule and the tactic
    (`derivative_operator_parts`), so the premise line and the chain
    cannot disagree about what the goal wraps."""
    if chain_goal is None:
        return premises
    goal_derivative = primitives.derivative_operator_parts(chain_goal)
    goal_operand = goal_derivative[1] if goal_derivative else None

    def restates(premise):
        if primitives.covers_goal(premise['input'], chain_goal):
            return True
        return (goal_operand is not None
                and primitives.covers_goal(premise['input'], goal_operand))

    return [p for p in premises if not restates(p)]


def run_instruction(instruction, ledger=None, on_step=None, model=None,
                    max_turns=DEFAULT_MAX_TURNS, on_plot=None,
                    plot_backend=None, proof_goal=None, tikz_backend=None,
                    model_name=None, providers=(), chain_goal=None,
                    budget=None, grace_period=None, backend=None, route=None,
                    prewarm=None, form=None):
    """Run one do! instruction through the agent.

    Returns {ok, status, steps, assumptions, premises, final_result,
    final_provenance, branch_topology, abandoned_paths, figures,
    figure_error, summary, strategy_routes, strategy_route_stages,
    context_prewarm[, error]}.
    The last three are non-ledger run metadata: which recorded strategy routes
    were delivered to this run, which of their required stages the finished
    ledger reached, and what the preparation stage selected. Descriptive only
    — a heuristic match over instruction text and a model's selection gate
    nothing.

    `prewarm` forces the preparation stage on or off for this run; by default
    it follows `TOYMATH_PREWARM`. With it off, the executor's initial
    developer instructions are byte-identical to what they were before the
    stage existed.
    Every run that is not in proof mode is a SCRIPT-form run: the model
    writes Python cells (`run_cell`) that the script sandbox runs, and on a
    machine where that sandbox cannot start the run is refused up front with
    the reason (DoAgentError) - never moved to the tool form. A proof-mode
    run (`proof_goal`) is the TOOL form. `form` is an internal override, not
    a user setting; a script-form run's result also carries `form` and
    `script` (cells, calls, refusals, a per-cell log).
    `premises` are the inputs no recorded step of this run produced — the
    boundary of what it checked. An entry carrying `derived_from` is NOT a
    stated premise: it is a structural member (a system row, a conjunct) of
    the named earlier step's CHECKED result, retyped only because the
    per-unknown tactics cannot consume a whole system. Presentation must
    count the two apart and drop neither (`ledger.split_premises`).
    `steps` are the ledger steps this run added; `final_result` is the
    cell's chainable value. Successful figures are returned as run-local
    illustration records and also reach the optional
    `on_plot(caption, [{kind, data, height?}, ...])` streaming callback, where
    kind is png/html/svg. A final failed figure attempt is returned in
    `figure_error`. When a backend argument is None the configured one is
    auto-detected (TOYMATH_SANDBOX). The agent loop runs in a private thread
    with its own asyncio loop, so notebook display must happen after this
    function returns to the Jupyter kernel's event-loop thread.

    Jupyter Stop (KeyboardInterrupt) cancels the provider run and closes
    the session within a bounded grace period. A cancelled run keeps every
    step it committed - those replay - but designates no chainable result:
    `status` is "interrupted" (or "budget_exhausted"), `final_result` is
    None, and a verified candidate appears only as a labelled
    `partial_result`.
    """
    prewarm = context_prewarm.enabled() if prewarm is None else bool(prewarm)
    # decided once, here, before anything is spent: a run that cannot run in
    # its form refuses now, never after a preparation call
    form = _run_form(form, proof_goal)
    if route is not None:
        # notebook-local routing: backend, model, and provider order travel
        # together so a run cannot mix one backend with another's model
        backend = backend if backend is not None else route.backend
        model_name = model_name if model_name is not None else route.model
        providers = providers or route.providers
    # Set up tracing before the backend builds its model: build_model
    # consults observability.active() to decide whether to leave Agents-SDK
    # tracing on.
    observability.setup()
    session = prepare_session(ledger=ledger, on_step=on_step,
                              on_plot=on_plot, plot_backend=plot_backend,
                              tikz_backend=tikz_backend,
                              proof_goal=proof_goal, chain_goal=chain_goal)
    if chain_goal is None:
        # A bare cell states no goal, so the fallback has nothing to check
        # its guess against. Read the cell's own formula, when it has exactly
        # one, purely so the fallback can ask whether its value is about the
        # question. Never a requirement on the run: it gates no tactic, no
        # designation and no replay, and a run whose steps do not corroborate
        # it is left exactly as permissive as before.
        try:
            session.implicit_goal = cell_input.sole_formula(instruction)
        except Exception:
            session.implicit_goal = None
    budget = budget if budget is not None else AgentBudget()
    cancellation = CancellationToken()
    backend = resolve_backend(backend=backend, model=model,
                              model_name=model_name, providers=providers,
                              max_turns=max_turns)
    runner = None
    if form == SCRIPT_FORM:
        # The run owns one sandbox host, wired to its cancellation: Stop
        # closes the session FIRST, then kills the process. No process
        # starts until the first cell.
        import script_form
        runner = script_form.CellRunner(session, cancellation=cancellation)
    dispatcher = ToolDispatcher(
        make_tool_bindings(session, form=form, runner=runner), cancellation,
        budget=budget, serialize=getattr(backend, 'serialize_tools', False))
    # Shape matching happens BEFORE the backend starts: a matching record
    # rides the initial developer instructions. Never authority — steering
    # only, and `match` swallows its own failures so a malformed route file
    # can never take a derivation down.
    matched = strategy_routes.match(instruction)
    trace_metadata = {'mode': 'prove' if proof_goal is not None else 'do'}
    if form == SCRIPT_FORM:
        trace_metadata['form'] = SCRIPT_FORM
    if matched:
        trace_metadata['strategy_routes'] = ','.join(
            route['id'] for route in matched)
    # The preparation stage: one selection call on this run's own backend and
    # model, before the executor exists. It ADDS to the lexical match and can
    # never subtract from it, it writes nothing the parser did not already
    # know, and every failure path leaves the run exactly as it was before
    # this stage existed.
    selection = context_prewarm.prewarm(
        instruction, backend, cancellation=cancellation,
        routes=strategy_routes.load(), trace_metadata=dict(trace_metadata),
        model=model_name) if prewarm else context_prewarm.disabled()
    if cancellation.cancelled:
        # Stop pressed during preparation: the executor is never started, and
        # the cell ends as a clean interrupted run with nothing recorded.
        session.close(cancellation.reason or USER)
        if runner is not None:
            runner.close(cancellation)
        observability.flush()
        return _with_form_metadata(_with_route_metadata(
            finalize_session(
                session,
                agent_base.AgentOutcome(
                    status=agent_base.status_for_reason(cancellation.reason)),
                max_turns=max_turns),
            matched, selection, (), ()), runner)
    preload, preloaded, dropped = context_prewarm.preload_markdown(
        selection.skills,
        surface='script' if form == SCRIPT_FORM else 'agent')
    # a preloaded subject is loaded: its tactics must run without the
    # executor first calling load_skill for content it already has
    session.loaded_skills.update(preloaded)
    delivered = context_prewarm.union(matched, selection.routes)
    # what the run was actually given is what a stop reason may be answered
    # from: the nudge quotes a delivered stage, never the wider library
    session.delivered_routes = delivered
    if delivered != matched:
        trace_metadata['strategy_routes'] = ','.join(
            route['id'] for route in delivered)
    if preloaded:
        trace_metadata['preloaded_skills'] = ','.join(preloaded)
    if form == SCRIPT_FORM:
        developer_instructions = script_form.build_prompt(
            plotting=session.plot_backend is not None,
            tikz=session.tikz_backend is not None,
            routes=delivered, preload=preload, preloaded=preloaded,
            goal=session.chain_goal)
    else:
        developer_instructions = build_prompt(
            plotting=session.plot_backend is not None,
            tikz=session.tikz_backend is not None,
            prove_mode=proof_goal is not None,
            proof_claim_id=(session.proof_claim_id or 'c1'),
            routes=delivered, preload=preload, preloaded=preloaded)
    request = AgentRequest(
        instruction=instruction,
        developer_instructions=developer_instructions,
        dispatcher=dispatcher,
        cancellation=cancellation,
        model=model_name,
        budget=budget,
        trace_metadata=trace_metadata)
    try:
        handle = backend.start(request)
        # One place decides what cancellation means, whoever noticed first:
        # the kernel thread on Stop, or a tool worker that ran out of budget.
        # The session closes BEFORE the provider is asked to stop, so no tool
        # call racing the interrupt can still append a step.
        cancellation.add_listener(
            lambda reason: (session.close(reason), handle.cancel(reason)))
        try:
            outcome = wait_interruptibly(handle, cancellation,
                                         grace_period=grace_period,
                                         budget=budget)
        except KeyboardInterrupt:
            # Stop landed in the narrow window between starting the run and
            # entering the wait; the run is still ours to contain, and the
            # notebook must not be handed a live worker with an open session
            session.close(USER)
            handle.cancel(USER)
            outcome = wait_interruptibly(handle, cancellation,
                                         grace_period=grace_period,
                                         budget=budget)
    finally:
        # every exit path ends the sandbox: completion, Stop, budget,
        # failure, and a backend that refused to start at all
        if runner is not None:
            runner.close(cancellation)
    if outcome.cancelled:
        session.close(cancellation.reason or USER)
    observability.flush()
    result = finalize_session(session, outcome, max_turns=max_turns)
    return _with_form_metadata(
        _with_route_metadata(result, delivered, selection, preloaded,
                             dropped), runner)


def _with_form_metadata(result, runner):
    """A script-form run says so, and what its cells did. Run metadata only,
    like the route metadata: it gates nothing and enters no step. A
    tool-form result is returned untouched, so its shape is exactly what it
    was before the script form existed."""
    if runner is not None:
        result['form'] = SCRIPT_FORM
        result['script'] = runner.metadata()
    return result


def _with_route_metadata(result, delivered, selection, preloaded, dropped):
    """Attach the run's non-ledger routing and preparation metadata.

    Always present: a later failure can then say whether guidance was absent,
    mismatched, or delivered and ignored - and, with the reach report,
    whether a delivered route's required stages actually ran. All of it is
    DESCRIPTIVE. None of it gates designation, admission or replay: a route
    match is a heuristic over instruction text and a prewarm selection is a
    model's guess, and this is exactly where such judgements must not become
    authority.

    `context_prewarm` is what makes the gen-32 scar attributable now that
    every run's context can differ: it records which skills were preloaded,
    which record the selection added, and - when the stage fell back - why.
    """
    result['strategy_routes'] = [route['id'] for route in delivered]
    result['strategy_route_stages'] = strategy_routes.required_stage_reach(
        delivered, [step.get('op') for step in result.get('steps') or ()])
    result['context_prewarm'] = selection.metadata(preloaded, dropped)
    return result


# ---------------------------------------------------------------------------
# finalizer: one run's result, assembled from the ledger
# ---------------------------------------------------------------------------

def _designated_result(session, steps):
    """The run's value and its provenance, in precedence order."""
    root_claim = (session.ledger.get_claim(session.proof_claim_id)
                  if session.proof_claim_id is not None else None)
    if session.result_override is not None:
        return session.result_override, session.result_provenance
    if root_claim is not None and root_claim.get('verdict') != 'open':
        return root_claim['conclusion']['endpoint'], {
            'status': root_claim['verdict'], 'source': 'claim',
            'claim': root_claim['id'],
            'steps': root_claim['conclusion']['steps'],
            'method': root_claim['conclusion']['closure'],
        }
    if session.open_selection is not None:
        # the agent recorded a run-level open outcome: no certified result
        # exists, so no fallback value may masquerade as one
        provenance = dict(session.open_selection.get('provenance') or {})
        provenance['selection'] = session.open_selection['id']
        return None, provenance
    if root_claim is not None:
        return None, {
            'status': 'open', 'source': 'claim',
            'claim': root_claim['id'],
            'reason': 'no mechanically checked closing chain was recorded',
        }
    last_transform = next((s for s in reversed(steps)
                           if s.get('result') is not None), None)
    if last_transform is not None:
        # Fallback, not a designation: the step is verified, but nothing
        # says its result answers the instruction.  When a saved command
        # supplied a mathematical goal, the fallback must close it too.
        provenance = {
            'status': 'verified', 'source': 'ledger',
            'step': last_transform['id'], 'method': 'last-step',
        }
        if not _reaches_chain_goal(session, provenance, steps=steps):
            # The admission check already lets the agent repair a detached
            # set_result call.  If it stops instead, the same detached step
            # must not re-enter through the undesignated fallback.
            return None, {
                'status': 'unverified', 'source': 'ledger',
                'step': last_transform['id'],
                'method': 'last-step-disconnected',
                'reason': _DISCONNECTED_RESULT,
            }
        if not _reaches_implicit_goal(session, steps, last_transform['id']):
            # Same refusal for a bare cell whose one formula the run itself
            # worked on: the guess that "last" means "the answer" has been
            # contradicted by the run's own chaining.  Deliberately the same
            # outcome shape as above — no new outcome category — with the
            # compared expression named so the reason is checkable.
            return None, {
                'status': 'unverified', 'source': 'ledger',
                'step': last_transform['id'],
                'method': 'last-step-disconnected',
                'implicit_goal': session.implicit_goal,
                'reason': _BARE_DISCONNECTED % session.implicit_goal,
            }
        return last_transform['result'], provenance
    return None, None


def finalize_session(session, outcome, max_turns=None):
    """Assemble one run's result from the ledger and the provider outcome.

    Provider-neutral by construction: everything mathematical here is read
    back out of the session's own records, and `outcome.final_text` is
    unverified narrative that can never become a result.
    """
    steps = session.new_steps()
    final, provenance = _designated_result(session, steps)
    marker_ids = [s['id'] for s in steps if s.get('op') == 'branch']
    topology = session.ledger.presentation_topology(
        final_provenance=(None if session.result_selection is not None
                          else provenance),
        marker_ids=marker_ids)
    # Run-scoped ids, shared by the assumption line and the premise line
    # below: `presentation_topology` reads the WHOLE shared notebook ledger
    # (correct for the ledger's own views), so a run that put nothing on the
    # displayed spine must not inherit that spine as its own report.
    run_steps = [s for s in steps if s.get('result') is not None]
    run_ids = [s['id'] for s in run_steps]
    spine = [sid for sid in topology['spine'] if sid in set(run_ids)]
    if provenance and provenance.get('status') == 'unverified':
        final_assumptions = []
    elif spine:
        # this run reached the displayed spine, so the answer rests on the
        # WHOLE chain - including any earlier cell's steps it continued from,
        # whose conditions really do still condition this result. Dropping
        # them would understate what a certified answer assumes.
        final_assumptions = topology['spine_assumptions']
    else:
        # No chain of this run's own: an open outcome, a cancelled cell, or a
        # run whose every call was refused. Report the conditions THIS RUN
        # recorded rather than the shared ledger's whole list (live: a cell
        # that stopped open with one assumption-free step rendered sixteen
        # conditions from earlier cells above its own "outcome: open"
        # banner). Same helper the spine uses, so a `cases_assemble` in this
        # run still discharges the hypotheses it consumed - a raw union
        # would re-list mutually exclusive case hypotheses as joint ones.
        from ledger import _chain_assumptions
        final_assumptions = _chain_assumptions(run_steps)
    # the boundary of what this run checked: inputs no recorded step produced,
    # each already labelled by the ledger as stated or as a retyped part of an
    # earlier checked result. Restricted to steps this run recorded, so a shared notebook
    # ledger does not re-attribute an earlier cell's givens to this one.
    # A run that recorded no result-bearing step stated NOTHING: pass the
    # empty id list through rather than falling back to the whole-ledger
    # scan (live: a run whose every tactic call was refused reported an
    # earlier cell's integrand as its own stated premise, and a
    # figure-only cell claimed to rest on every prior cell's givens).
    final_premises = _stated_premises(
        session.ledger.premises(spine or run_ids),
        session.chain_goal)
    figure_events = session.figure_events()
    figures = [{'id': event['id'], 'caption': event['caption'],
                'figures': event['figures']}
               for event in figure_events if event['status'] == 'ok']
    last_figure = figure_events[-1] if figure_events else None
    figure_error = (dict(last_figure)
                    if last_figure and last_figure['status'] == 'error'
                    else None)
    out = {'ok': outcome.status == agent_base.COMPLETED,
           'status': outcome.status,
           # provider-side facts about the run (backend, model, turn ids,
           # any native tool the model reached for) - never mathematics
           'outcome_metadata': dict(outcome.metadata or {}),
           'steps': steps,
           'claims': session.new_claims(),
           'assumptions': final_assumptions,
           'premises': final_premises,
           'final_result': final, 'final_provenance': provenance,
           'branch_topology': topology,
           'abandoned_paths': topology['abandoned_paths'],
           # Run-local UI artifacts only; never ledger evidence or replay.
           'figures': figures, 'figure_error': figure_error,
           # what the stop-reason nudge did, if the run stopped open. Run
           # metadata beside the route metadata, and read the same way: it
           # gates nothing and appears in no step.
           'stop_nudge': session.nudge_metadata(),
           # the agent's stated decisions and what the ledger established
           # under each: displayed evidence computed from the records, never
           # authority (see `decisions.py`)
           'decisions': decisions.coverage(
               session.ledger, run=session.run, spine=topology['spine'],
               refusals=session._decision_refusals,
               outcome=('open' if session.open_selection is not None
                        else 'result' if final else None),
               open_reason=((session.open_selection or {}).get('provenance')
                            or {}).get('reason')),
           'summary': None}
    if outcome.cancelled:
        return _finalize_cancelled(out, outcome, final, provenance)
    if outcome.status == agent_base.FAILED:
        _finalize_failure(out, outcome, session, provenance, max_turns)
    else:
        summary = outcome.final_text or ''
        open_claims = any((c.get('verdict') or 'open') == 'open'
                          for c in out['claims'])
        if (session.proof_claim_id is not None or open_claims
                or session.open_selection is not None):
            # an open claim must stay visibly unfinished: prose can never
            # substitute for the missing chain, in prove! or plain do!
            summary = _cap_prove_summary(summary)
            out['summary_unverified'] = True
        out['summary'] = summary
    return out


_CANCEL_MESSAGES = {
    agent_base.INTERRUPTED: 'stopped by the user',
    agent_base.BUDGET_EXHAUSTED: 'the run budget was exhausted',
    agent_base.CAPABILITY_VIOLATION: (
        'the run used a capability outside the ToyMath tool surface and was '
        'invalidated'),
}


def _finalize_cancelled(out, outcome, final, provenance):
    """A cancelled cell keeps its checked steps and chains nothing.

    Everything committed before the session closed stays in the notebook
    ledger and still replays. What the cell must not do is act finished:
    no chainable value, no execution-history backreference, and no closing
    narrative — the model never got to write one, and a candidate recorded
    moments before Stop was never confirmed as the answer.
    """
    verified = bool(final) and (provenance or {}).get('status') not in (
        None, 'unverified', 'open')
    message = _CANCEL_MESSAGES.get(outcome.status, 'stopped')
    if outcome.metadata.get('grace_exceeded'):
        message += '; the provider did not acknowledge cancellation in time'
    out.update(ok=False, cancelled=True, final_result=None,
               final_provenance=None, summary=None,
               partial_result=final if verified else None,
               partial_provenance=provenance if verified else None,
               error=outcome.error or message)
    return out


def _finalize_failure(out, outcome, session, provenance, max_turns):
    if not outcome.metadata.get('turn_limit'):
        out['error'] = outcome.error or 'the agent run failed'
        return
    out['turn_limit_reached'] = True
    # a run whose LAST turn committed a verified designated result is
    # finished, not failed: only the closing prose was lost. The last-step
    # fallback does not count - nothing there says the value answers the
    # instruction - and an open claim or open outcome means the derivation
    # really is unfinished.
    open_claims = any((c.get('verdict') or 'open') == 'open'
                      for c in out['claims'])
    if (session.result_override is not None
            and (provenance or {}).get('status') == 'verified'
            and not open_claims
            and session.open_selection is None):
        out['ok'] = True
        out['status'] = agent_base.COMPLETED
        out['summary'] = None
    else:
        limit = max_turns if max_turns is not None else '?'
        out['error'] = (f'stopped after {limit} turns - partial '
                        f'derivation shown')


def _strip_dangling_math(text):
    """Drop an unterminated trailing math block a hard cap left behind."""
    while True:
        for opener, closer in (('\\[', '\\]'), ('\\(', '\\)')):
            idx = text.rfind(opener)
            if idx != -1 and text.find(closer, idx) == -1:
                text = text[:idx].rstrip()
                break
        else:
            if text.count('$') % 2:
                text = text[:text.rfind('$')].rstrip()
            return text


def _cap_prove_summary(text, max_lines=2, max_chars=280):
    """Keep prove-mode prose subordinate to the replayable artifact."""
    lines = [line.strip() for line in (text or '').splitlines()
             if line.strip()]
    clipped = ' '.join(lines[:max_lines])
    truncated = len(lines) > max_lines or len(clipped) > max_chars
    if len(clipped) > max_chars:
        cut = clipped[:max_chars]
        # prefer a sentence boundary so the cap never stops mid-formula
        dot = cut.rfind('. ')
        clipped = cut[:dot + 1] if dot >= 40 else cut.rstrip()
    stripped = _strip_dangling_math(clipped)
    truncated = truncated or stripped != clipped
    if truncated:
        stripped += ' … [narrative truncated; record claims and steps]'
    return stripped
