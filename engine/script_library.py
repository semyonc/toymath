"""script_library.py - the sandbox-side library for script cells.

This file runs INSIDE the Pyodide sandbox (``script_runner.mjs``), never in
the kernel. The kernel reads it and sends its source in the ``init`` frame,
because the sandbox has no read access to the engine directory; the runner
installs it as the module ``toymath_script``. It imports ``toymath_host``, a
module only the runner provides, so importing this file in the kernel fails
on purpose.

What a cell sees (the namespace ``_install`` builds from the kernel's
manifest):

* one function per registry tactic, positional or keyword by the registry's
  argument names; a list goes into the one variadic argument. A ``Handle``
  crosses the bridge as its reference, anything else as text;
* ``Handle`` - a recorded result, or a checked part of one, BY REFERENCE
  (``@s12``, ``@s12.rhs``, ``@goal``). ``latex`` is display text the kernel
  sent; the kernel never reads it back. Selectors ``.lhs .rhs .rows()
  .pieces() .terms()`` ask the kernel; nothing here computes a part;
* ``Result`` - the reply of a tactic that records no step (``equal``,
  ``lemmas``, ``decide``), with the same printable surface;
* ``Refused`` - raised when the kernel declines; the steps recorded before
  it stay recorded;
* ``problem`` (a handle to ``@goal``, or None when the run has no goal),
  ``answer(h)``, ``step("s12")``, ``skill(name)`` (alias ``load_skill``;
  the skill's text arrives in the cell's reply, not as a return value),
  ``note(text, from_step=None)``.

Nothing here is trusted by the kernel. A cell can rewrite every object in
this module, forge handles and write frames by hand; the kernel resolves
each reference against its own ledger or refuses it, and treats every frame
as a request. Step ids are the shared ledger's numbering: nothing here
assumes a run starts at ``s1``.
"""
import io as _io
import json as _json
import sys as _sys

import toymath_host as _host

# the kernel decides how much of this the model reads, and says when it
# cuts; this cap only bounds the frame
_MAX_PRINTED = 16000
_MAX_ERROR = 600
_MAX_VARIABLES = 60
_MAX_LISTED = 30


class Refused(Exception):
    """The kernel declined a request. Nothing was recorded for it; the steps
    recorded before it stay recorded."""

    def __init__(self, op, error):
        super().__init__(f'{op}: {error}')
        self.op = op
        self.error = error


class BridgeError(BaseException):
    """The bridge to the kernel is closed or out of step; the cell stops.

    A BaseException so that ``except Exception`` around a tactic call does
    not swallow it: past this point no reply can be matched to its request.
    """


_state = {'seq': 0, 'cell': 0, 'ns': None}


def _rpc(frame):
    """Send one request and return the kernel's reply to it."""
    _state['seq'] += 1
    seq = _state['seq']
    frame['seq'] = seq
    try:
        line = _host.call(_json.dumps(frame))
    except Exception as exc:
        raise BridgeError(f'the bridge to the kernel failed: {exc}') from None
    try:
        reply = _json.loads(line)
    except ValueError:
        raise BridgeError('the kernel sent a reply that is not JSON') from None
    if (not isinstance(reply, dict) or reply.get('t') != 'reply'
            or reply.get('seq') != seq):
        raise BridgeError(
            f'a reply that is not this request\'s arrived (expected seq '
            f'{seq}); a frame was written to the bridge by hand')
    return reply


def _cell_line():
    """The line of the cell that is running, for the kernel's log only."""
    frame = _sys._getframe(1)
    while frame is not None:
        if frame.f_code.co_filename == '<cell>':
            return frame.f_lineno
        frame = frame.f_back
    return None


class Handle(object):
    """A recorded result, or a checked part of one, held by reference.

    ``ref`` is what the kernel resolves; ``latex`` is the text it sent for
    you to read, and editing it changes nothing the engine uses. ``str(h)``
    is that text, so an f-string around a handle is typed text, checked as
    typed text.
    """
    __slots__ = ('ref', 'latex', 'check')

    def __init__(self, ref, latex, check=None):
        self.ref = ref
        self.latex = latex
        self.check = check

    def __str__(self):
        return self.latex

    def __format__(self, spec):
        return format(self.latex, spec)

    def __repr__(self):
        return f'<{self.ref}: {self.latex}>'

    def _select(self, selector):
        reply = _rpc({'t': 'select', 'of': self.ref, 'selector': selector,
                      'line': _cell_line()})
        if not reply.get('ok'):
            raise Refused(selector, reply.get('error'))
        return [Handle(part.get('ref'), part.get('latex', ''))
                for part in reply.get('parts') or []]

    @property
    def lhs(self):
        """The left side of a relation."""
        return self._select('lhs')[0]

    @property
    def rhs(self):
        """The right side of a relation."""
        return self._select('rhs')[0]

    def rows(self):
        """The rows of a comma system of relations, or the conjuncts of a
        conjunction."""
        return self._select('rows')

    def pieces(self):
        """The pieces a step recorded (the sub-integrals of a linearity
        split)."""
        return self._select('pieces')

    def terms(self):
        """The top-level signed summands; refused unless they add back up
        to the whole."""
        return self._select('terms')


class Result(object):
    """The reply of a tactic that records no step (``equal``, ``lemmas``,
    ``decide``): the kernel's record, with a handle's printable surface.
    ``bool(r)`` is True for a ``yes`` verdict."""
    __slots__ = ('op', 'verdict', 'latex', 'record')

    ref = None
    check = None

    def __init__(self, record):
        self.record = record
        self.op = record.get('op')
        self.verdict = record.get('verdict')
        result = record.get('result')
        self.latex = result if isinstance(result, str) else (
            self.verdict if isinstance(self.verdict, str) else '')

    def __bool__(self):
        return self.verdict == 'yes' if self.verdict is not None else True

    def __str__(self):
        return self.latex

    def __format__(self, spec):
        return format(self.latex, spec)

    def __repr__(self):
        return f'<{self.op}: {self.latex}>'


def _wire(value):
    if isinstance(value, Handle):
        return value.ref
    if value is None:
        return None
    return str(value)


_OMITTED = object()


def _tactic(name, params, summary):
    names = [param[0] for param in params]
    kinds = [param[1] for param in params]

    def tactic(*args, **kwargs):
        values = list(args)
        for key, value in kwargs.items():
            if key not in names:
                raise TypeError(f'{name}() has no argument {key!r}; its '
                                f'arguments are: {", ".join(names)}')
            index = names.index(key)
            while len(values) <= index:
                values.append(_OMITTED)
            if values[index] is not _OMITTED:
                raise TypeError(f'{name}() got {key!r} twice')
            values[index] = value
        argv = []
        for index, value in enumerate(values):
            kind = kinds[min(index, len(kinds) - 1)] if kinds else None
            if isinstance(value, (list, tuple)):
                if kind != 'variadic':
                    label = names[index] if index < len(names) else 'it'
                    raise TypeError(f'{name}(): {label} takes one '
                                    'expression, not a list')
                argv.extend(_wire(item) for item in value)
            else:
                argv.append(None if value is _OMITTED else _wire(value))
        while argv and argv[-1] is None:
            argv.pop()
        reply = _rpc({'t': 'call', 'fn': name, 'args': argv,
                      'line': _cell_line()})
        if not reply.get('ok'):
            raise Refused(name, reply.get('error'))
        if reply.get('ref'):
            return Handle(reply['ref'], reply.get('latex', ''),
                          reply.get('check'))
        return Result(reply.get('record') or {})

    tactic.__name__ = name
    tactic.__qualname__ = name
    tactic.__doc__ = summary
    return tactic


def step(ref):
    """A handle to a recorded step, or a part of one, by id: ``step("s12")``,
    ``step("@s12.rhs")``. Naming a step is not forging it: the kernel
    resolves the id against its own ledger or refuses."""
    if isinstance(ref, Handle):
        ref = ref.ref
    ref = str(ref).strip()
    if not ref.startswith('@'):
        ref = '@' + ref
    reply = _rpc({'t': 'describe', 'ref': ref, 'line': _cell_line()})
    if not reply.get('ok'):
        raise Refused('step', reply.get('error'))
    return Handle(reply.get('ref'), reply.get('latex', ''),
                  reply.get('check'))


def answer(value):
    """Designate the run's result: a handle (by reference) or typed text.
    Returns the kernel's record of the designation."""
    reply = _rpc({'t': 'answer', 'arg': _wire(value), 'line': _cell_line()})
    if not reply.get('ok'):
        raise Refused('answer', reply.get('error'))
    return reply.get('record')


def skill(name):
    """Load a subject skill so its tactics run. The skill's text arrives in
    the cell's reply, built by the kernel; this returns a short
    confirmation."""
    reply = _rpc({'t': 'skill', 'name': str(name), 'line': _cell_line()})
    if not reply.get('ok'):
        raise Refused('skill', reply.get('error'))
    return reply.get('text', '')


def note(text, from_step=None):
    """A short unverified note in the ledger; ``from_step`` (a handle or an
    id) marks a branch the next step must resume."""
    frame = {'t': 'note', 'text': str(text), 'line': _cell_line()}
    if from_step is not None:
        frame['from'] = _wire(from_step)
    reply = _rpc(frame)
    if not reply.get('ok'):
        raise Refused('note', reply.get('error'))
    return reply.get('record')


def _install(manifest):
    """Build the cell namespace from the kernel's manifest (JSON text)."""
    manifest = _json.loads(manifest)
    ns = {'__name__': '__cell__'}
    for name, entry in manifest.get('tactics', {}).items():
        ns[name] = _tactic(name, entry.get('args', []), entry.get('summary'))
    goal = manifest.get('goal')
    ns.update(Refused=Refused, Handle=Handle, Result=Result, answer=answer,
              step=step, skill=skill, load_skill=skill, note=note,
              problem=Handle('@goal', goal) if goal else None)
    _state['ns'] = ns


def _variables(ns):
    out = {}
    for key, value in list(ns.items()):
        if len(out) >= _MAX_VARIABLES:
            break
        if key.startswith('_'):
            continue
        if isinstance(value, Handle):
            out[key] = value.ref
        elif (isinstance(value, (list, tuple)) and value
              and len(value) <= _MAX_LISTED
              and all(isinstance(item, Handle) for item in value)):
            out[key] = [item.ref for item in value]
    return out


def _error_line(exc):
    line = None
    tb = exc.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code.co_filename == '<cell>':
            line = tb.tb_lineno
        tb = tb.tb_next
    return line


def _run_cell(code, n):
    """Run one cell; return the ``done`` frame (JSON text)."""
    _state['cell'] = n
    ns = _state['ns']
    out = _io.StringIO()
    saved = _sys.stdout, _sys.stderr
    _sys.stdout = _sys.stderr = out
    error = None
    try:
        exec(compile(code, '<cell>', 'exec'), ns)
    except SyntaxError as exc:
        error = f'SyntaxError: {exc.msg} (cell line {exc.lineno})'
    except BaseException as exc:
        label = 'Refused' if isinstance(exc, Refused) \
            else type(exc).__name__
        error = (f'{label}: {str(exc)[:_MAX_ERROR]} '
                 f'(cell line {_error_line(exc)})')
    finally:
        _sys.stdout, _sys.stderr = saved
    printed = out.getvalue()
    if len(printed) > _MAX_PRINTED:
        printed = '...' + printed[-_MAX_PRINTED:]
    try:
        variables = _variables(ns)
    except BaseException:
        variables = {}
    _state['seq'] += 1
    return _json.dumps({'t': 'done', 'seq': _state['seq'], 'n': n,
                        'error': error, 'printed': printed,
                        'variables': variables})
