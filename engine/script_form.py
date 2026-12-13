#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""script_form.py - the script form of a do! run: its prompt, its
`run_cell` binding, and the reply the model reads after a cell.

In the script form the model writes Python cells in which every tactic is a
function returning a HANDLE to a recorded step. The cells run in the script
sandbox (`script_sandbox.ScriptHost`, one process per run); every tactic call
crosses the bridge and is served by `tactic_registry.invoke_agent`, the seam
the tool form's `run_tactic` uses. So the ledger, the oracle, skill gating,
refusal accounting, references and replay are one code path with the tool
form. What differs is what the model SEES:

* the tools: `run_cell` and `set_open`, plus `plot` and `tikz` when their
  sandboxes resolved (`agent_do.make_tool_bindings(..., form='script')`).
  `set_open`, `plot` and `tikz` are the tool form's own bindings, unchanged;
* the prompt: the script rules plus a function reference rendered from the
  registry, then the route block and the preloaded skill block exactly as
  the tool form appends them (`build_prompt`);
* the reply after each cell, built here from `ScriptHost.run_cell`'s reply,
  which is itself built from the kernel's records. Only the printed text, the
  variable names and the error text come from the sandbox, and the reply
  says which is which.

Steering, never authority, as everywhere else: nothing in this module
records, checks or designates anything. A cell's answer goes through
`set_result` inside the host; an open outcome through the shared `set_open`.
"""
import os
import re

import strategy_routes
import tactic_registry
import tactic_skills

__all__ = ['SCRIPT_TOOL_NAMES', 'build_prompt', 'function_reference',
           'CellRunner', 'render_reply']

#: the script form's fixed tools, in the order the model sees them
SCRIPT_TOOL_NAMES = ('run_cell', 'set_open')

# ---------------------------------------------------------------------------
# the prompt
# ---------------------------------------------------------------------------

# The wording is the wider pilot's (48 live runs, 2026-12-13), changed only
# where the pilot measured friction: the `problem` line is per run (a bare
# cell's `problem` is None, and one call passed it), a loaded skill's text
# now arrives in the cell's reply, and the reply lists only the variables a
# cell created or changed.
SCRIPT_RULES = r"""# ToyMath, script form

You solve the task by writing Python cells and running them with `run_cell`.
The engine checks every move; you decide the strategy.

{problem}
- Every tactic is a Python function, positional or keyword by the argument
  names below. It returns a HANDLE to its checked result, or raises `Refused`
  carrying the engine's reason. A recorded step stays recorded.
- Pass handles forward. Never paste a result back as text: a handle argument
  is a formal link, a string argument is new text you propose and the engine
  checks. Variable names, operators and new expressions (a substitution, a
  proposed integrand, a value) are strings.
- `print(h)` or `h.latex` shows a handle's text. `h.pieces()` gives the
  sub-integrals of an `integrate_linearity` result, `h.terms()` the summands,
  `h.rows()` the rows of a system, `h.lhs` / `h.rhs` the sides of a relation
  - all as handles.
- Where a signature says STEP, pass the handle of that step. A variadic
  STEP argument takes several handles or a list of them.
- To build a new expression around a held result use an f-string:
  rf"\lim_{{x \to \infty}} {h}".
- Variables persist between cells. Use loops and helper functions for
  repeated moves, `try/except Refused` to choose between rules, `print()` to
  look at anything. Aim for few cells. After a cell you read the steps it
  recorded, what it printed, and the variables it created or changed.
- `skill("limits")` loads another subject: its functions run from then on,
  and its full guidance arrives in that cell's reply. A subject's functions
  are refused until it is loaded; `core` is loaded, and so is every subject
  whose guidance is given below.
- `step("s12")` rebuilds a handle from a step id; `note("...")` records a
  short unverified remark.
- Finish with `answer(handle)`: when the task states an expression, the
  engine accepts it only if a checked chain connects it to `problem`.

A skill's function interface is written in this form; its prose (the core
rules below included), and any route, were written for a call-by-name
interface. Read `run_tactic name [A, B]` as `name(A, B)`, a cited step id as
that step's handle, `set_result` as `answer`, `load_skill` as `skill`, and
`comment` as `note`.

## Core functions

These run from the start; a subject's functions are listed at the end of its
guidance when you load it.
"""

_PROBLEM_GIVEN = (
    '- `problem` is a handle to the expression this task states:\n'
    '      {goal}\n'
    '  Start from it and pass it forward; never retype it.')

#: what the problem line adds for a goal of a recognised shape, read by the
#: same readers the handle's selectors call
_PROBLEM_SYSTEM = ('  It is a system of {n} rows: `problem.rows()` gives a '
                   'handle to each,\n  in order.')
_PROBLEM_RELATION = ('  It is a relation: `problem.lhs` and `problem.rhs` '
                     'give its sides.')

#: the most of the goal's text the prompt repeats
PROBLEM_SHOWN = 600

_PROBLEM_NONE = (
    '- This task states no single expression, so `problem` is None. Type the\n'
    '  expression from the task as a string, and never pass `problem` to a\n'
    '  function.')

# The plot tool's Python is a different interpreter from the cells: a model
# that has just written cells over handles would otherwise reach for them
# inside `plot` code.
_PLOT_NOTE = """
`plot` code runs in its own sandbox, not in your cells: tactic functions and
handles do not exist there, so pass any values into it as literals.
"""


def _problem_line(goal):
    """The one per-run line: what `problem` is, with its text and - for a
    system or a relation - the selectors that reach its parts. 9 of 24
    pilot runs spent their first cell on `print(problem)`."""
    if not (isinstance(goal, str) and goal.strip()):
        return _PROBLEM_NONE
    text = ' '.join(goal.split())
    if len(text) > PROBLEM_SHOWN:
        text = text[:PROBLEM_SHOWN] + ' ...'
    line = _PROBLEM_GIVEN.format(goal=text)
    shape = _problem_shape(goal)
    return line + ('\n' + shape if shape else '')


def _problem_shape(goal):
    import references
    try:
        rows = references.parts(goal, 'row')
    except Exception:
        rows = []
    if len(rows) >= 2:
        return _PROBLEM_SYSTEM.format(n=len(rows))
    try:
        references.parts(goal, 'lhs')
    except Exception:
        return ''
    return _PROBLEM_RELATION


def function_reference(skills=None):
    """One line per registry tactic of `skills` (every skill when None),
    grouped by owning skill: the call shape in the registry's own argument
    names, and its summary. Generated, never hand-written, so it cannot
    drift from what the library builds. The always-on prompt lists `core`
    only: a subject's functions are refused until it is loaded, and the
    pilot's four "belongs to unloaded skill" refusals were functions the
    model could see but had not loaded."""
    lines = []
    by_skill = {}
    for spec in tactic_registry.TACTICS:
        if skills is None or spec.skill in skills:
            by_skill.setdefault(spec.skill, []).append(spec)
    for skill in sorted(by_skill):
        lines.append(f'# {skill}')
        for spec in by_skill[skill]:
            lines.append(f'{tactic_registry.usage(spec, "script")}  # '
                         f'{spec.summary}')
    return '\n'.join(lines)


#: the core skill's sections every run carries, rendered from its SKILL.md
#: (the tool form reads the same text); its CLI paragraph is left out
CORE_SECTIONS = ('Core workflow', 'Decisions', 'Trust rules')
_CORE_DROP = ('CLI', '--goal')

#: the tool form's `_DO_RULES` in the script dialect. Its `claim` bullet has
#: no meaning in a script run and is left out; its first bullet (one tool
#: call per move, results fed back verbatim) is what cells over handles
#: replace. Every other rule is here, worded for cells; a test names each.
SCRIPT_DO_RULES = """
## do! mode

- Load only the subject skills this derivation needs, each when its
  boundary is reached.
- A step's check is shown in brackets after it in the reply (`[agree]`).
  If a function refuses or its check disagrees, change strategy. Never
  present an unverified result as the answer.
- Confirm equation candidates with `substitute` plus `evaluate` when cheap.
- When the goal is reached, call `answer` once with an established value,
  then stop calling tools and reply in one short sentence. A detached value
  after transforming steps is refused; a query-only value is unverified.
- The notebook renders the verified chain, assumptions, figures and final
  value from the ledger itself. Never restate ledger steps, retype results,
  draw markdown tables, or write image links in your final reply.
- `note` takes short plain-text strategy remarks; do not put scratch work in
  notes. When abandoning a recorded path to resume from an earlier result,
  pass that step as `note(text, from_step=h)` and feed `h` to the next
  function; to abandon a recorded step itself, pass that step and restart
  from its recorded input. Pass `from_step` only when the very next move
  resumes there.
- If every applicable route is exhausted and no checked value answers the
  task, call the `set_open` tool once with a short reason naming the exact
  missing move and what you tried, formulas in $...$, then stop. Open
  records that THIS session certified nothing - never that no solution
  exists. Never dress the last step up as the answer instead.
"""


def core_rules():
    """The core skill's measured rules, from its own SKILL.md."""
    return tactic_skills.section_markdown('core', CORE_SECTIONS,
                                          drop=_CORE_DROP)


def build_prompt(plotting=False, tikz=False, routes=(), preload='',
                 preloaded=(), goal=None):
    """The script form's developer instructions for one run.

    In order: the script rules (with the per-run `problem` line), the core
    functions, the core skill's measured rules rendered from its SKILL.md,
    the subject-skill catalog, the do!-mode rules in the script dialect,
    the figure rules when their tools exist, then the route and preload
    blocks. `goal` is the run's `chain_goal`: it decides the one per-run
    line, what `problem` is. The route block and the preloaded skill block are rendered
    by the same calls and appended in the same way as `agent_do.build_prompt`
    appends them, so a route reaches both forms byte for byte.
    """
    from agent_do import _PLOT_RULES, _TIKZ_RULES
    text = '\n'.join([SCRIPT_RULES.replace('{problem}', _problem_line(goal)),
                      '```', function_reference(('core',)), '```', '',
                      core_rules(), '',
                      tactic_skills.catalog_markdown(surface='script'),
                      SCRIPT_DO_RULES])
    if plotting:
        text += _PLOT_RULES + _PLOT_NOTE
    if tikz:
        text += _TIKZ_RULES
    route_block = strategy_routes.render(routes, loaded=preloaded)
    if route_block:
        text += '\n' + route_block
    if preload:
        text += '\n' + preload
    return text


# ---------------------------------------------------------------------------
# the reply a model reads after a cell
# ---------------------------------------------------------------------------

#: how much of a cell's printed output the reply shows (its tail)
PRINTED_SHOWN = 4000
#: the sandbox library's own cap on what a cell's output frame carries
#: (`script_library._MAX_PRINTED`; a test holds the two equal). Past it the
#: library keeps the tail behind a '...' and the true length is unknown.
LIBRARY_PRINTED_CAP = 16000


def _short(text, limit=420):
    text = '' if text is None else str(text)
    return text if len(text) <= limit else text[:limit] + ' ...'


def _signature(value):
    """What a variable holds, for telling a changed variable from an
    unchanged one: its reference spelling(s), never its display text."""
    if isinstance(value, list):
        return tuple(item.get('ref') for item in value)
    return value.get('ref')


def _show_variable(name, value):
    if isinstance(value, list):
        return f'{name} = [' + ', '.join(
            f'<{item["ref"]}> {_short(item["latex"], 100)}'
            for item in value) + ']'
    return f'{name} = <{value["ref"]}> {_short(value["latex"])}'


_SKILL_HEADER = (
    'SKILL LOADED: {name!r} - its functions run from now on. Its guidance '
    'follows, ending with its function interface; the prose was written for '
    'call-by-name, so read `run_tactic name [A, B]` as `name(A, B)`.')


def render_reply(reply, previous=None, redact=None):
    """The text the model reads after one cell, and the variable baseline the
    next cell's reply compares against.

    Built from `ScriptHost.run_cell`'s reply, which is the kernel's own
    record of the cell (steps read back from the ledger by id, the host's
    refusal log, the designation). `previous` is what the last reply showed
    (name -> signature); only variables that are new or hold something else
    are listed. A cell that ran in a fresh process starts from an empty
    baseline: the earlier process's variables are gone. `redact` hides host
    paths (`_redactor`) in every piece of text that came from the cell.
    """
    redact = redact or (lambda text: text)
    status = reply.get('status')
    stats = reply.get('stats') or {}
    baseline = {} if (previous is None or 'startup_ms' in stats) \
        else dict(previous)
    lines = []
    for note in reply.get('notes') or ():
        lines.append('NOTE: ' + redact(note))
    for step in reply.get('steps') or ():
        if step.get('op') in ('comment', 'branch'):
            lines.append(f'{step["id"]} note: '
                         f'{_short(redact(step.get("text")), 160)}')
            continue
        line = (f'{step["id"]} {step["op"]} -> '
                f'{_short(step.get("result"), 260)}   '
                f'[{step.get("check") or "-"}]')
        assumptions = step.get('assumptions')
        if assumptions:
            line += '  assumes ' + _short(', '.join(
                str(item) for item in assumptions), 160)
        lines.append(line)
    refusals = list(reply.get('refusals') or ())
    error = reply.get('error')
    if status == 'error' and refusals and str(error or '').startswith(
            'Refused'):
        refusals = refusals[:-1]       # the uncaught one is the error below
    if refusals:
        lines.append(f'({len(refusals)} refused call(s) were caught by your '
                     'try/except)')
        for refusal in refusals[:3]:
            what = refusal.get('tactic') or refusal.get('request')
            lines.append(f'  refused {what}: '
                         + _short(redact(str(refusal.get('error'))), 200))
    if status == 'error':
        lines.append(_short(redact(str(error)), 900))
        lines.append('The cell stopped at that line. Steps and variables '
                     'from before it are kept.')
    elif status == 'unavailable':
        lines.append('UNAVAILABLE: ' + _short(redact(str(error)), 700))
        lines.append('No cell can run in this run. Call the set_open tool '
                     'and say that the script sandbox could not start.')
    elif status != 'completed':
        lines.append(f'{str(status).upper()}: '
                     f'{_short(redact(str(error)), 700)}')
    variables = reply.get('variables') or {}
    current = {name: _signature(value) for name, value in variables.items()
               if name != 'problem'}
    changed = [name for name, signature in current.items()
               if baseline.get(name) != signature]
    if changed:
        lines.append('new or changed variables:')
        lines.extend('  ' + _show_variable(name, variables[name])
                     for name in changed)
    received = reply.get('printed') or ''
    raw = received.rstrip()
    if raw:
        # lengths are counted on the text as the cell printed it, before
        # redaction, so a redacted path never reads as a cut
        total = max(reply.get('printed_chars') or 0, len(received))
        shown = raw[-PRINTED_SHOWN:]
        if total > LIBRARY_PRINTED_CAP:
            lines.append(f'printed (TRUNCATED: the last {len(shown)} of '
                         f'more than {LIBRARY_PRINTED_CAP} characters):')
        elif len(shown) < len(raw) or total > len(received):
            lines.append(f'printed (TRUNCATED: the last {len(shown)} of '
                         f'{total} characters):')
        else:
            lines.append('printed:')
        lines.extend('  ' + line
                     for line in redact(shown).lstrip('\n').splitlines())
    for name in reply.get('skills_loaded') or ():
        try:
            content = tactic_skills.render(name, surface='script')
        except (OSError, ValueError):
            continue
        lines.append('')
        lines.append(_SKILL_HEADER.format(name=name))
        lines.append('')
        lines.append(content)
    answer = reply.get('answer')
    if answer:
        provenance = answer.get('provenance') or {}
        cited = provenance.get('step')
        lines.append(
            'ANSWER ACCEPTED' + (f' ({cited})' if cited else '')
            + ' - the task is closed: stop calling tools and reply in one '
            'short sentence; the notebook renders the checked chain itself.')
    if status in ('killed', 'interrupted', 'unavailable'):
        current = {}                    # the process and its variables died
    # a last pass over everything: a step's typed input, a variable name and
    # a note all came from the cell too (each piece above is redacted before
    # it is shortened, so a cut cannot leave half a path behind)
    text = (redact('\n'.join(lines))
            or 'ok (nothing recorded, nothing printed)')
    return text, current


# ---------------------------------------------------------------------------
# path redaction: what a cell can see of the host
# ---------------------------------------------------------------------------

def _redactor():
    """Replace host paths a cell can read (`os.environ['_']`,
    `Deno.mainModule`, the cached Pyodide package) by placeholders in the
    text the model reads. The sandbox reaches nothing through them; this
    only keeps the user's name and layout out of the model's context."""
    pairs = []
    checkout = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    home = os.path.expanduser('~')
    for path, label in ((checkout, '<toymath>'), (home, '<home>')):
        if path and path not in ('/', '~') and len(path) > 1:
            pairs.append((path, label))
            real = os.path.realpath(path)
            if real != path:
                pairs.append((real, label))
    pairs.sort(key=lambda pair: -len(pair[0]))
    if not pairs:
        return lambda text: text
    pattern = re.compile('|'.join(re.escape(path) for path, _ in pairs))
    labels = dict(pairs)
    return lambda text: pattern.sub(lambda m: labels[m.group(0)], text) \
        if isinstance(text, str) else text


# ---------------------------------------------------------------------------
# one run's cells
# ---------------------------------------------------------------------------

class CellRunner(object):
    """The script form's `run_cell` for one run: the run's `ScriptHost`, and
    the bookkeeping that turns each host reply into the text the model reads.

    The run owns the host. `close` ends it on every exit path: after a Stop
    it only makes sure the process is gone (the cancellation listener already
    closed the session, then killed the sandbox), and it never waits on a
    cell still running on a provider worker thread.
    """

    def __init__(self, session, cancellation=None, host=None, limits=None):
        if host is None:
            import script_sandbox
            host = script_sandbox.ScriptHost(session, limits=limits,
                                             cancellation=cancellation)
        self.session = session
        self.host = host
        self.cells = []
        self.unavailable = None
        self._shown = None
        self._redact = _redactor()

    def run(self, code):
        reply = self.host.run_cell(code)
        text, self._shown = render_reply(reply, self._shown, self._redact)
        if reply.get('status') == 'unavailable' and self.unavailable is None:
            self.unavailable = reply.get('error')
        stats = reply.get('stats') or {}
        self.cells.append({
            'cell': reply.get('cell'), 'status': reply.get('status'),
            'reason': reply.get('reason'),
            'steps': [step.get('id') for step in reply.get('steps') or ()],
            'calls': reply.get('calls'),
            'refusals': len(reply.get('refusals') or ()),
            'skills_loaded': list(reply.get('skills_loaded') or ()),
            'answer': bool(reply.get('answer')),
            'engine_ms': stats.get('engine_ms'),
            'cell_ms': stats.get('cell_ms'),
            'code': code if isinstance(code, str) else None})
        return text

    def binding_function(self):
        """The plain function `agent_do._binding` derives `run_cell` from:
        its name, docstring and signature are the model-visible tool."""
        runner = self

        def run_cell(code: str) -> str:
            """Run one Python cell against the ToyMath engine.

            Args:
                code: Python source for this cell; variables persist.
            """
            return runner.run(code)
        return run_cell

    def close(self, cancellation=None):
        """End the run's sandbox. Idempotent."""
        if cancellation is not None and cancellation.cancelled:
            self.host.stop(cancellation.reason or 'user')
        else:
            self.host.close()

    def metadata(self):
        """What the run's cells did: run metadata, never ledger content."""
        host = self.host
        return {
            'cells': len(self.cells),
            'tactic_calls': host.calls,
            'refusals': host.refusals,
            'startup_ms': [round(s * 1000, 1)
                           for s in host.startup_seconds],
            'unavailable': self.unavailable,
            'cell_log': list(self.cells),
        }
