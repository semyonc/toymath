#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""script_sandbox.py - the kernel side of script cells.

A script cell is model-written Python in which every tactic is a function
returning a handle to a recorded step. The cell runs in a SEPARATE process
(Pyodide under Deno, ``script_runner.mjs``); every tactic call crosses a
synchronous JSON-line bridge back to the kernel, where the real `DoSession`
lives. `ScriptHost` owns that process and serves every frame a cell sends.

The trust story, in the order it is enforced:

* **The grant list is the boundary.** The process runs with
  ``--quiet --no-prompt --cached-only --deny-import
  --allow-read=<cached pyodide package>`` and nothing else: no network, no
  write, no environment, no subprocess, no system information, and no
  remote ``import()`` (Deno grants that one by default, so it is denied by
  name rather than left to the cache being empty). Its environment is scrubbed (`plot_sandbox._child_env`),
  it is spawned in its own process group (Jupyter's Interrupt signals the
  kernel's whole group), and its CPU time is capped. It never shares a
  process or a grant list with the figure sandboxes: the plot sandbox holds
  network grants and the TikZ renderer holds ``--allow-env``.
* **Every frame is a request.** A frame names an operation; nothing in it is
  taken as a fact. A tactic call is served by `tactic_registry.invoke_agent`
  - the same function ``run_tactic`` calls - so skill gating, the session
  lock, recording, refusal accounting and the decision tag are one code path
  with the tool form. A handle crosses as a reference (``@s12``,
  ``@s12.rhs``, ``@goal``) and is passed to that seam unchanged; the host
  resolves nothing itself. Selector requests are answered by
  `references.resolve`/`references.parts`, the readers replay re-applies.
* **The reply is the kernel's.** What `run_cell` returns is built from the
  kernel's own records: the steps the served calls recorded, read back from
  the ledger by id, and the host's own refusal log. Only the printed output,
  the variable names and the error text come from the sandbox (the
  references the variables claim are re-resolved here, and dropped when they
  do not resolve).
* **Framing is checked, then killed.** A frame that is not one JSON object
  on one line, is too long, or does not carry the next ``seq`` means the
  bridge is out of step, and the host stops the sandbox. So does the idle
  limit (no frame for `IDLE_SECONDS` while the sandbox computes - engine
  time inside a call does not count), the memory watchdog, and the frame
  cap. Recorded steps stay; variables go; the next cell starts a fresh
  process, where ``step("s12")`` rebuilds a handle.
* **Stop closes the session first** (`DoSession.close` is the ledger
  mutation boundary), then kills the process group. Nothing in the kernel
  inspects cell source.

Limits are module constants, overridable per host through `Limits`. The
values are PROPOSED defaults the user has not yet confirmed.
"""
import atexit
import ctypes
import ctypes.util
import json
import os
import re
import select
import signal
import struct
import subprocess
import sys
import threading
import time
import weakref
from dataclasses import dataclass

import plot_sandbox
import references
import tactic_registry

_HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER_PATH = os.path.join(_HERE, 'script_runner.mjs')
LIBRARY_PATH = os.path.join(_HERE, 'script_library.py')
#: must match the npm: specifier in script_runner.mjs (and pyodide_runner.mjs,
#: so both sandboxes share one cached package)
PYODIDE_VERSION = '0.28.3'

# --- limits: PROPOSED defaults, not yet confirmed by the user ---------------
MAX_CELLS_PER_RUN = 60
MAX_CALLS_PER_RUN = 250            # tactic calls, refused ones included
MAX_CALLS_PER_CELL = 60
IDLE_SECONDS = 10.0                # sandbox compute between two frames
MAX_RESIDENT_BYTES = 1 << 30       # 1 GiB, polled by the memory watchdog
# --- guards this module adds beside the five above --------------------------
MAX_FRAMES_PER_CELL = 600          # requests of any kind, so a loop that
                                   # ignores refusals cannot spin forever
CPU_SECONDS = 600                  # RLIMIT_CPU of the process: bounds a
                                   # spinning sandbox the kernel died under
STARTUP_SECONDS = 60.0             # Pyodide loads in about one second
WATCHDOG_INTERVAL = 0.1
MAX_FRAME_BYTES = 1 << 20
MAX_CELL_CHARS = 100_000
MAX_ARGS = 64
MAX_ARG_CHARS = 20_000
MAX_PRINTED_CHARS = 8000
MAX_ERROR_CHARS = 2000
MAX_VARIABLES = 60
STDERR_TAIL_BYTES = 8192

# run_cell statuses
COMPLETED = 'completed'        # the cell ran to its end
ERROR = 'error'                # the cell raised (an uncaught Refused included)
KILLED = 'killed'              # the host stopped the sandbox (see `reason`)
INTERRUPTED = 'interrupted'    # the run was stopped; the session is closed
REFUSED = 'refused'            # the cell was not run
UNAVAILABLE = 'unavailable'    # the sandbox could not be started

_KILL_DETAIL = {
    'idle': 'no frame arrived for {idle:g} s while the cell computed (an '
            'endless loop?)',
    'memory': 'it exceeded the memory limit of {memory} MiB resident',
    'protocol': 'the bridge went out of step: {detail}',
    'frames': 'the cell sent more than {frames} requests',
    'exited': 'the sandbox process ended unexpectedly{detail}',
    'stale': 'it kept sending frames after its cell reported done',
}

# `--deny-import` narrows, it grants nothing: Deno's `import` permission is
# GRANTED by default (measured inside a cell), so without it only
# `--cached-only` stood between a cell and remote code, and a module already
# in the user's global Deno cache would load. The `npm:pyodide` specifier
# the runner itself imports is not governed by that permission.
_FLAGS_ALLOWED = ('--quiet', '--no-prompt', '--cached-only', '--deny-import')


@dataclass(frozen=True)
class Limits:
    """Per-host limits; every field defaults to the module constant."""
    cells_per_run: int = MAX_CELLS_PER_RUN
    calls_per_run: int = MAX_CALLS_PER_RUN
    calls_per_cell: int = MAX_CALLS_PER_CELL
    idle_seconds: float = IDLE_SECONDS
    resident_bytes: int = MAX_RESIDENT_BYTES
    frames_per_cell: int = MAX_FRAMES_PER_CELL
    cpu_seconds: int = CPU_SECONDS
    startup_seconds: float = STARTUP_SECONDS
    watchdog_interval: float = WATCHDOG_INTERVAL


# ---------------------------------------------------------------------------
# where the sandbox comes from
# ---------------------------------------------------------------------------

_PACKAGE_DIRS = {}


def package_dir(deno):
    """The cached Pyodide package (the only path the sandbox may read), or
    None. `--cached-only` keeps the run offline: a machine that never drew
    a figure needs the package fetched once, out of band."""
    if deno is None:
        return None
    if deno not in _PACKAGE_DIRS:
        cache = plot_sandbox._npm_cache_dir(deno)
        path = (os.path.join(cache, 'registry.npmjs.org', 'pyodide',
                             PYODIDE_VERSION) if cache else None)
        if (path is None or ',' in path
                or not os.path.isfile(os.path.join(path, 'pyodide.asm.wasm'))):
            path = None
        _PACKAGE_DIRS[deno] = path
    return _PACKAGE_DIRS[deno]


def unavailable_reason(deno=None):
    """Why no sandbox can start here, or None when one can."""
    if os.name != 'posix':
        return ('the script sandbox needs a POSIX host (process groups, '
                'select over pipes)')
    deno = deno or plot_sandbox._find_deno()
    if deno is None:
        return 'deno not found - install it (brew install deno)'
    if not os.path.isfile(RUNNER_PATH) or not os.path.isfile(LIBRARY_PATH):
        return 'the script runner or its library is missing'
    if package_dir(deno) is None:
        return (f'pyodide {PYODIDE_VERSION} is not in the deno npm cache; '
                'fetch it once, out of band (draw one figure, or run '
                f'`deno cache npm:pyodide@{PYODIDE_VERSION}`)')
    return None


def sandbox_flags(package):
    """The complete Deno flag list: one read grant, one explicit denial.
    No grant may be added to it."""
    return [*_FLAGS_ALLOWED, f'--allow-read={package}']


def manifest(session):
    """What the library builds the cell namespace from: the goal and one
    entry per registry tactic, in the registry's own argument names."""
    tactics = {}
    for spec in tactic_registry.TACTICS:
        args = []
        for arg in spec.agent_args:
            kind = ('variadic' if arg.nargs in ('+', '*')
                    else 'required' if arg.required else 'optional')
            args.append([arg.name, kind])
        tactics[spec.name] = {'args': args, 'summary': spec.summary}
    goal = getattr(session, 'chain_goal', None)
    return {'goal': goal if isinstance(goal, str) and goal.strip() else None,
            'tactics': tactics}


def _trace_call(frame):
    """A tactic call as it crossed the bridge, for its trace observation:
    the function and its arguments (references stay references)."""
    args = frame.get('args')
    if isinstance(args, list):
        args = [arg if not isinstance(arg, str) else _clip(arg, 1000)
                for arg in args[:MAX_ARGS]]
    return {'fn': frame.get('fn'), 'args': args}


def _trace_reply(body):
    """What the host answered: the step's reference and check, a record's
    text, or the refusal exactly as the cell received it."""
    if not body.get('ok'):
        return {'ok': False, 'error': body.get('error')}
    if 'ref' in body:
        return {'ok': True, 'ref': body.get('ref'),
                'latex': _clip(body.get('latex'), 1000),
                'check': body.get('check')}
    return {'ok': True,
            'record': _clip(json.dumps(body.get('record'), default=str,
                                       ensure_ascii=False), 1000)}


def script_dialect(error, tactic=None):
    """A refusal re-spelled in the script form's own terms.

    The registry and the session API word their refusals for the tool form
    (`usage: limit_evaluate EXPR VALUE [ASSUMING]`, `call
    load_skill('limits') first`, `set_result designates ...`), and existing
    tests pin those strings, so they are left exactly as they are and
    translated HERE, where the host turns an answer into the frame the cell
    receives: the exception the cell sees, the host's refusal log and so the
    kernel-built reply all carry the same script-form text. `tactic` is the
    function the cell called, when it called one.
    """
    text = str(error)
    text = re.sub(r'\bload_skill\(', 'skill(', text)
    text = re.sub(r'\bset_result\b', 'answer', text)
    spec = tactic_registry.BY_NAME.get(tactic) if tactic else None
    if spec is not None:
        agent = tactic_registry.usage(spec, 'agent')
        script = tactic_registry.usage(spec, 'script')
        text = text.replace(f'usage: {agent}', f'call it as {script}')
        text = text.replace(f'expected {agent}', f'expected {script}')
        for arg in spec.agent_args:
            text = re.sub(rf'\bmissing {re.escape(arg.metavar)}\b',
                          f'missing argument {arg.name}', text)
            text = re.sub(rf'(?<![\w.]){re.escape(arg.metavar)} must be',
                          f'{arg.name} must be', text)
    return text


# ---------------------------------------------------------------------------
# the memory watchdog's reader: no dependency, no subprocess when avoidable
# ---------------------------------------------------------------------------

def _darwin_reader():
    """`proc_pid_rusage` from libproc: `ri_resident_size` of rusage_info_v0
    (offset 64: a 16-byte uuid, then six uint64 counters before it)."""
    path = ctypes.util.find_library('proc') or '/usr/lib/libproc.dylib'
    function = ctypes.CDLL(path, use_errno=True).proc_pid_rusage
    function.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    function.restype = ctypes.c_int

    def read(pid):
        buffer = ctypes.create_string_buffer(256)   # v0 needs 96 bytes
        if function(pid, 0, buffer) != 0:
            return None
        return struct.unpack_from('=Q', buffer.raw, 64)[0]
    return read


def _procfs_read(pid, root='/proc', page_size=None):
    """Resident bytes from Linux's `<root>/<pid>/statm` (its second field
    counts resident pages). `root` and `page_size` exist so the reader can
    be tested on a machine that has no procfs."""
    try:
        with open(os.path.join(root, str(pid), 'statm'),
                  encoding='ascii') as fh:
            pages = int(fh.read().split()[1])
        return pages * (page_size or os.sysconf('SC_PAGE_SIZE'))
    except (OSError, ValueError, IndexError):
        return None


def _ps_read(pid):
    try:
        out = subprocess.run(['ps', '-o', 'rss=', '-p', str(pid)],
                             capture_output=True, timeout=5,
                             env=plot_sandbox._child_env())
        return int(out.stdout.split()[0]) * 1024
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def _select_reader():
    if sys.platform == 'darwin':
        try:
            return 'libproc', _darwin_reader()
        except (OSError, AttributeError):
            pass
    if os.path.isfile(f'/proc/{os.getpid()}/statm'):
        return 'procfs', _procfs_read
    return 'ps', _ps_read


#: which reader the watchdog uses here ('libproc', 'procfs' or 'ps')
RESIDENT_READER, resident_bytes = _select_reader()


# ---------------------------------------------------------------------------
# one sandbox process
# ---------------------------------------------------------------------------

class _Exited(Exception):
    """The sandbox closed its end of the bridge."""


class _Idle(Exception):
    """No frame (or no room in the sandbox's input) within the limit."""


class _Violation(Exception):
    """A frame the protocol cannot place; the detail says why."""


_LIVE = weakref.WeakSet()


@atexit.register
def _kill_survivors():
    for box in list(_LIVE):
        box.kill('exited')


class _Sandbox(object):
    """One Deno + Pyodide process and its two pipes. Not thread-safe except
    for `kill`, which any thread may call."""

    def __init__(self, deno, package, limits):
        self.limits = limits
        self.flags = sandbox_flags(package)
        command = [deno, 'run', *self.flags, RUNNER_PATH]
        # RLIMIT_CPU through the shell rather than preexec_fn, which is not
        # safe in a threaded kernel. `exec` keeps the pid, so the process
        # group is still the sandbox's own.
        argv = ['/bin/sh', '-c',
                'ulimit -t "$1" 2>/dev/null; shift; exec "$@"',
                'toymath-script', str(int(limits.cpu_seconds)), *command]
        self.started = time.monotonic()
        self.proc = subprocess.Popen(
            argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, env=plot_sandbox._child_env(), cwd='/',
            bufsize=0, close_fds=True, start_new_session=True)
        self.pid = self.proc.pid
        self.kill_reason = None
        self.kill_detail = ''
        self.peak_resident = 0
        self.last_seq = 0
        self.cells = 0
        self.ready = None
        self._buffer = bytearray()
        self._stderr = bytearray()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        os.set_blocking(self.proc.stdin.fileno(), False)
        _LIVE.add(self)
        threading.Thread(target=self._drain_stderr, daemon=True,
                         name='toymath-script-stderr').start()
        threading.Thread(target=self._watch_memory, daemon=True,
                         name='toymath-script-watchdog').start()

    # -- lifecycle ---------------------------------------------------------
    def alive(self):
        return self.proc.poll() is None

    def kill(self, reason, detail=''):
        """Kill the process group. The first reason given is the one kept."""
        with self._lock:
            if self.kill_reason is None:
                self.kill_reason = reason
                self.kill_detail = detail
        self._stop.set()
        if self.proc.poll() is None:
            try:
                os.killpg(self.pid, signal.SIGKILL)
            except OSError:
                pass
        try:
            self.proc.wait(5)
        except subprocess.TimeoutExpired:
            pass
        _LIVE.discard(self)

    def dispose(self):
        """Kill if needed and close the pipes. Call from the thread that
        reads the bridge, never while another thread may be reading it."""
        self.kill(self.kill_reason or 'closed')
        for pipe in (self.proc.stdin, self.proc.stdout):
            try:
                pipe.close()
            except OSError:
                pass

    def stderr_tail(self):
        with self._lock:
            return bytes(self._stderr).decode('utf-8', 'replace')

    def _drain_stderr(self):
        pipe = self.proc.stderr
        try:
            while True:
                data = pipe.read1(4096) if hasattr(pipe, 'read1') \
                    else os.read(pipe.fileno(), 4096)
                if not data:
                    break
                with self._lock:
                    self._stderr += data
                    del self._stderr[:-STDERR_TAIL_BYTES]
        except (OSError, ValueError):
            pass
        finally:
            try:
                pipe.close()
            except OSError:
                pass

    def _watch_memory(self):
        limit = self.limits.resident_bytes
        while not self._stop.is_set() and self.proc.poll() is None:
            size = resident_bytes(self.pid)
            if size is not None:
                self.peak_resident = max(self.peak_resident, size)
                if limit and size > limit:
                    self.kill('memory', f'{size >> 20} MiB')
                    return
            self._stop.wait(self.limits.watchdog_interval)

    # -- frames --------------------------------------------------------------
    def send(self, frame, timeout):
        """Write one frame; the sandbox must make room within `timeout`."""
        data = memoryview((json.dumps(frame, ensure_ascii=False) + '\n')
                          .encode('utf-8'))
        fd = self.proc.stdin.fileno()
        deadline = time.monotonic() + timeout
        while data:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _Idle('the sandbox stopped reading its input')
            try:
                _, writable, _ = select.select([], [fd], [], remaining)
            except (OSError, ValueError):
                raise _Exited()
            if not writable:
                continue
            try:
                written = os.write(fd, data)
            except BlockingIOError:
                continue
            except OSError:
                raise _Exited()
            data = data[written:]

    def recv(self, timeout):
        """Read one frame: a JSON object with a string `t`, on one line."""
        fd = self.proc.stdout.fileno()
        deadline = time.monotonic() + timeout
        while True:
            end = self._buffer.find(b'\n')
            if end >= 0:
                break
            if len(self._buffer) > MAX_FRAME_BYTES:
                raise _Violation(f'a frame longer than {MAX_FRAME_BYTES} '
                                 'bytes')
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _Idle()
            try:
                readable, _, _ = select.select([fd], [], [], remaining)
            except (OSError, ValueError):
                raise _Exited()
            if not readable:
                continue
            try:
                data = os.read(fd, 1 << 16)
            except OSError:
                raise _Exited()
            if not data:
                raise _Exited()
            self._buffer += data
        line = bytes(self._buffer[:end])
        del self._buffer[:end + 1]
        if len(line) > MAX_FRAME_BYTES:
            raise _Violation(f'a frame longer than {MAX_FRAME_BYTES} bytes')
        try:
            frame = json.loads(line)
        except ValueError:
            raise _Violation('a line that is not JSON')
        if not isinstance(frame, dict) or not isinstance(frame.get('t'), str):
            raise _Violation('a line that is not a frame object')
        return frame

    def quiet(self):
        """True when nothing the sandbox wrote is waiting to be read."""
        if self._buffer:
            return False
        fd = self.proc.stdout.fileno()
        try:
            readable, _, _ = select.select([fd], [], [], 0)
        except (OSError, ValueError):
            return True
        if not readable:
            return True
        try:
            data = os.read(fd, 1 << 16)
        except OSError:
            return True
        self._buffer += data
        return not data


# ---------------------------------------------------------------------------
# the host
# ---------------------------------------------------------------------------

class _BadRequest(ValueError):
    """A well-formed frame asking for something malformed; refused."""


class _Cell(object):
    """Bookkeeping for one cell, all of it the kernel's own."""

    def __init__(self, n):
        self.n = n
        self.calls = 0
        self.frames = 0
        self.step_ids = []
        self.refusals = []
        self.answer = None
        self.skills = []
        self.engine_seconds = 0.0
        self.startup = None        # seconds, when this cell started a process
        self.started = time.monotonic()


def _clip(text, limit, tail=False):
    if not isinstance(text, str):
        return None
    if len(text) <= limit:
        return text
    return ('...' + text[-limit:]) if tail else (text[:limit] + '...')


class ScriptHost(object):
    """One run's script sandbox: one persistent process, its protocol, and
    the bookkeeping that turns what a cell did into a reply built from the
    kernel's records.

    ``run_cell`` runs on the caller's thread and serves the cell's frames
    there until its ``done``; one cell at a time. ``stop`` may be called from
    any thread (it is what a cancellation token's listener should call):
    it closes the session FIRST, then kills the sandbox.
    """

    def __init__(self, session, limits=None, deno=None, cancellation=None):
        from agent_do import make_api
        self.session = session
        self.limits = limits if limits is not None else Limits()
        self.deno = deno or plot_sandbox._find_deno()
        self._api = make_api(session)
        self._cell_lock = threading.Lock()
        self._box_lock = threading.Lock()
        self._box = None
        self._library = None
        self._lost = None          # why the previous process is gone
        self.cells = 0
        self.calls = 0             # tactic calls this run, refused included
        self.refusals = 0
        self.log = []              # one entry per served request
        self.stop_reason = None
        self.startup_seconds = []
        if cancellation is not None:
            cancellation.add_listener(self.stop)

    # -- lifecycle ---------------------------------------------------------
    @property
    def stopped(self):
        return self.stop_reason is not None

    @property
    def pid(self):
        box = self._box
        return box.pid if box is not None else None

    def stop(self, reason='user'):
        """Stop the run: close the session first (the ledger mutation
        boundary), then kill the sandbox. Idempotent; any thread."""
        self.session.close(reason)
        with self._box_lock:
            if self.stop_reason is None:
                self.stop_reason = reason or 'user'
            box = self._box
        if box is not None:
            box.kill('stopped')
        if self._cell_lock.acquire(blocking=False):
            try:
                self._discard()
            finally:
                self._cell_lock.release()

    def close(self):
        """End of the run: kill the sandbox. The session stays as it is."""
        with self._box_lock:
            box = self._box
        if box is not None:
            box.kill('closed')
        with self._cell_lock:
            self._discard()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def _discard(self):
        with self._box_lock:
            box, self._box = self._box, None
        if box is not None:
            box.dispose()

    def _start(self):
        """A fresh, initialised process, or raise _Exited/_Idle/OSError."""
        reason = unavailable_reason(self.deno)
        if reason is not None:
            raise OSError(reason)
        if self._library is None:
            with open(LIBRARY_PATH, encoding='utf-8') as fh:
                self._library = fh.read()
        box = _Sandbox(self.deno, package_dir(self.deno), self.limits)
        with self._box_lock:
            if self.stopped:
                box.kill('stopped')
                box.dispose()
                raise _Exited()
            self._box = box
        ready = box.recv(self.limits.startup_seconds)
        if ready.get('t') != 'ready':
            raise _Violation(f'expected ready, got {ready.get("t")!r}')
        box.ready = ready
        box.send({'t': 'init', 'library': self._library,
                  'manifest': manifest(self.session)},
                 self.limits.startup_seconds)
        inited = box.recv(self.limits.startup_seconds)
        if inited.get('t') != 'inited':
            raise _Violation(f'library failed to load: '
                             f'{_clip(str(inited.get("error")), 400)}')
        self.startup_seconds.append(time.monotonic() - box.started)
        return box

    def _sandbox(self, notes):
        """The live process for the next cell, starting one if needed."""
        box = self._box
        if box is not None and not box.alive():
            self._lost = box.kill_reason or 'exited'
            self._discard()
            box = None
        elif box is not None and not box.quiet():
            # the previous cell's process wrote after its `done`: whatever
            # it is doing is out of step with the kernel
            box.kill('stale')
            self._lost = 'stale'
            self._discard()
            box = None
        if box is None:
            if self._lost is not None:
                notes.append(
                    'this cell runs in a fresh sandbox: the previous one '
                    f'was stopped ({self._describe_kill(self._lost, "")}); '
                    'variables from earlier cells are gone, recorded steps '
                    'are kept - rebuild a handle with step("s12")')
                self._lost = None
            box = self._start()
        return box

    # -- the cell ----------------------------------------------------------
    def run_cell(self, code):
        """Run one cell in the sandbox; return the kernel-built reply."""
        with self._cell_lock:
            return self._run_cell(code)

    def _run_cell(self, code):
        if self.stopped or self.session.closed:
            return self._not_run(INTERRUPTED, 'this run was stopped; the '
                                 'session is closed and no cell runs')
        if not isinstance(code, str):
            return self._not_run(REFUSED, 'a cell is Python source text')
        if len(code) > MAX_CELL_CHARS:
            return self._not_run(REFUSED, f'a cell is at most '
                                 f'{MAX_CELL_CHARS} characters')
        if self.cells >= self.limits.cells_per_run:
            return self._not_run(REFUSED, f'the run has used its '
                                 f'{self.limits.cells_per_run} cells')
        self.cells += 1
        cell = _Cell(self.cells)
        notes = []
        try:
            box = self._sandbox(notes)
        except (OSError, _Exited, _Idle, _Violation) as exc:
            failed = self._box
            tail = failed.stderr_tail().strip() if failed is not None else ''
            self._discard()
            if self.stopped or self.session.closed:
                return self._reply(cell, INTERRUPTED, notes=notes,
                                   error='this run was stopped')
            detail = str(exc) or {
                '_Exited': 'the process exited',
                '_Idle': 'no ready frame in time'}.get(type(exc).__name__,
                                                      type(exc).__name__)
            if tail:
                detail += ' - ' + _clip(tail, 400, True)
            return self._reply(cell, UNAVAILABLE, notes=notes,
                               error=f'the sandbox could not start: {detail}')
        if box.ready is not None and cell.startup is None \
                and box.cells == 0:
            cell.startup = time.monotonic() - box.started
        box.cells += 1
        done = None
        reason = None
        detail = ''
        try:
            box.send({'t': 'cell', 'n': cell.n, 'code': code},
                     self.limits.idle_seconds)
            while True:
                frame = box.recv(self.limits.idle_seconds)
                seq = frame.get('seq')
                if type(seq) is not int or seq != box.last_seq + 1:
                    raise _Violation(
                        f'a {frame.get("t")!r} frame with seq {seq!r} where '
                        f'{box.last_seq + 1} was next')
                box.last_seq = seq
                if frame['t'] == 'done':
                    if frame.get('n') != cell.n:
                        raise _Violation(f'a done for cell {frame.get("n")!r}'
                                         f' during cell {cell.n}')
                    done = frame
                    break
                cell.frames += 1
                if cell.frames > self.limits.frames_per_cell:
                    reason = 'frames'
                    break
                reply = self._serve(frame, cell)
                reply.update(t='reply', seq=seq)
                box.send(reply, self.limits.idle_seconds)
        except _Idle:
            reason = 'idle'
        except _Violation as exc:
            reason, detail = 'protocol', str(exc)
        except _Exited:
            reason = box.kill_reason or 'exited'
            detail = box.kill_detail
        if done is not None:
            error = _clip(done.get('error'), MAX_ERROR_CHARS)
            printed = done.get('printed')
            reply = self._reply(
                cell, ERROR if error else COMPLETED, notes=notes,
                error=error,
                printed=_clip(printed, MAX_PRINTED_CHARS, True),
                variables=self._variables(done.get('variables')))
            if isinstance(printed, str):
                # measured here, so a reader can say plainly how much of the
                # printed text it is not showing
                reply['printed_chars'] = len(printed)
            return reply
        box.kill(reason, detail)
        reason = box.kill_reason
        detail = box.kill_detail or detail
        tail = box.stderr_tail().strip()
        self._discard()
        if reason == 'stopped' or self.stopped or self.session.closed:
            return self._reply(
                cell, INTERRUPTED, notes=notes,
                error=f'this run was stopped ({self.stop_reason or "user"})'
                      '; the session is closed and the steps already '
                      'recorded are final')
        if reason == 'exited' and tail:
            detail = ': ' + _clip(tail, 300, True)
        self._lost = None   # this reply says it; the next cell is fresh
        return self._reply(
            cell, KILLED, notes=notes, reason=reason,
            error=(f'the sandbox was stopped: '
                   f'{self._describe_kill(reason, detail)}. Variables are '
                   'gone; the steps recorded so far are kept. The next cell '
                   'starts a fresh sandbox - rebuild a handle with '
                   'step("s12")'))

    def _describe_kill(self, reason, detail):
        return _KILL_DETAIL.get(reason, reason or 'unknown').format(
            idle=self.limits.idle_seconds,
            memory=self.limits.resident_bytes >> 20,
            frames=self.limits.frames_per_cell, detail=detail or '')

    # -- serving one request ---------------------------------------------------
    def _serve(self, frame, cell):
        """Serve one request. A tactic call is also one trace observation,
        nested under the cell's span: the host serves a cell's frames on
        the thread that called `run_cell`, and on both backends that
        thread's tracing context IS the cell's span (the Agents SDK's
        function span, which `asyncio.to_thread` carries over; the Codex
        backend's `tool:run_cell`). Observability only, and nothing at all
        when tracing is off."""
        import observability
        if frame.get('t') != 'call' or not observability.active():
            return self._serve_request(frame, cell)
        name = frame.get('fn')
        name = name[:80] if isinstance(name, str) else '?'
        with observability.child_span(
                f'tactic:{name}', input=_trace_call(frame),
                metadata={'cell': cell.n, 'seq': frame.get('seq')}) as span:
            body = self._serve_request(frame, cell)
            observability.set_output(span, _trace_reply(body))
        return body

    def _serve_request(self, frame, cell):
        kind = frame['t']
        handler = self._HANDLERS.get(kind)
        started = time.monotonic()
        entry = {'cell': cell.n, 'seq': frame['seq'], 't': kind}
        line = frame.get('line')
        if type(line) is int:
            entry['line'] = line          # display metadata; decides nothing
        try:
            if handler is None:
                raise _BadRequest(f'unknown request {kind!r}')
            body = handler(self, frame, cell, entry)
        except (references.RefusedReference, _BadRequest) as exc:
            body = {'ok': False, 'error': str(exc)}
        except Exception as exc:  # an engine fault must not end the bridge
            body = {'ok': False,
                    'error': f'internal error: {type(exc).__name__}: {exc}'}
        cell.engine_seconds += time.monotonic() - started
        entry['ok'] = bool(body.get('ok'))
        if not entry['ok']:
            body['error'] = script_dialect(body.get('error'), entry.get('fn'))
            error = _clip(body['error'], MAX_ERROR_CHARS)
            entry['error'] = error
            refusal = {'request': kind, 'error': error}
            if entry.get('fn'):
                refusal['tactic'] = entry['fn']
            cell.refusals.append(refusal)
            self.refusals += 1
        self.log.append(entry)
        return body

    def _steps(self):
        with self.session._lock:
            return list(self.session.ledger.steps)

    def _serve_call(self, frame, cell, entry):
        name = frame.get('fn')
        args = frame.get('args')
        if not isinstance(name, str):
            raise _BadRequest('a call names its tactic in "fn"')
        entry['fn'] = name[:80]
        self.calls += 1
        cell.calls += 1
        if self.calls > self.limits.calls_per_run:
            raise _BadRequest(f'the run has used its '
                              f'{self.limits.calls_per_run} tactic calls')
        if cell.calls > self.limits.calls_per_cell:
            raise _BadRequest(f'this cell has used its '
                              f'{self.limits.calls_per_cell} tactic calls')
        if (not isinstance(args, list) or len(args) > MAX_ARGS
                or not all(arg is None or isinstance(arg, str)
                           for arg in args)):
            raise _BadRequest(f'a call\'s "args" is a list of at most '
                              f'{MAX_ARGS} strings or nulls')
        if any(arg is not None and len(arg) > MAX_ARG_CHARS for arg in args):
            raise _BadRequest(f'an argument is at most {MAX_ARG_CHARS} '
                              'characters')
        record = tactic_registry.invoke_agent(name, args, self.session)
        if not record.get('ok'):
            return {'ok': False, 'error': record.get('error')}
        recorded = record.get('step')
        if isinstance(recorded, dict) and recorded.get('id'):
            entry['step'] = recorded['id']
            cell.step_ids.append(recorded['id'])
            return {'ok': True, 'ref': '@' + recorded['id'],
                    'latex': record.get('result'),
                    'check': (record.get('check') or {}).get('status')}
        return {'ok': True, 'record': json.loads(
            json.dumps(record, ensure_ascii=False, default=str))}

    def _serve_select(self, frame, cell, entry):
        of, selector = frame.get('of'), frame.get('selector')
        kind = {'lhs': 'lhs', 'rhs': 'rhs', 'rows': 'row', 'pieces': 'piece',
                'terms': 'term'}.get(selector)
        if not isinstance(of, str) or kind is None:
            raise _BadRequest('a select names a reference in "of" and one of '
                              'lhs, rhs, rows, pieces, terms')
        reference = references.parse(of)
        steps = self._steps()
        goal = self.session.chain_goal
        text = references.resolve(reference, steps, goal=goal)
        step = (references.recorded_step(steps, reference.base)
                if not reference.is_goal and reference.whole else None)
        listed = references.parts(text, kind, step)
        if kind in ('lhs', 'rhs'):
            paths = [reference.path + ((kind,),)]
        else:
            paths = [reference.path + ((kind, index),)
                     for index in range(len(listed))]
        return {'ok': True, 'parts': [
            {'ref': references.Reference(reference.base, path).spelling(),
             'latex': latex} for path, latex in zip(paths, listed)]}

    def _serve_describe(self, frame, cell, entry):
        ref = frame.get('ref')
        if not isinstance(ref, str):
            raise _BadRequest('describe names a reference in "ref"')
        reference = references.parse(ref)
        steps = self._steps()
        text = references.resolve(reference, steps,
                                  goal=self.session.chain_goal)
        check = None
        if not reference.is_goal:
            step = references.recorded_step(steps, reference.base)
            check = (step.get('check') or {}).get('status')
        return {'ok': True, 'ref': reference.spelling(), 'latex': text,
                'check': check}

    def _serve_answer(self, frame, cell, entry):
        arg = frame.get('arg')
        if not isinstance(arg, str):
            raise _BadRequest('answer takes a reference or typed text')
        record = json.loads(self._api['set_result'](arg))
        if not record.get('ok'):
            return {'ok': False, 'error': record.get('error')}
        cell.answer = {key: record.get(key)
                       for key in ('result', 'provenance', 'selection')}
        return {'ok': True, 'record': cell.answer}

    def _serve_skill(self, frame, cell, entry):
        name = frame.get('name')
        if not isinstance(name, str):
            raise _BadRequest('skill takes a skill name')
        before = set(self.session.loaded_skills)
        text = self._api['load_skill'](name)
        if text.startswith('Cannot load skill'):
            return {'ok': False, 'error': text}
        new = sorted(set(self.session.loaded_skills) - before)
        cell.skills.extend(new)
        if new:
            # The skill's text is delivered in the cell's REPLY, built in the
            # kernel from `skills_loaded`, whatever the cell does with this
            # return value: in the pilot a returned text was discarded by 7
            # of 9 loads, and a second call only says "already loaded".
            text = (f'Loaded skill {new[0]!r}: its functions run from now '
                    'on, and its full guidance is in this cell\'s reply.')
        return {'ok': True, 'text': text}

    def _serve_note(self, frame, cell, entry):
        text, source = frame.get('text'), frame.get('from')
        if not isinstance(text, str) or not (source is None
                                             or isinstance(source, str)):
            raise _BadRequest('note takes text and an optional step')
        if source is not None and references.is_reference(source):
            source = references.resolve_step_id(
                references.parse(source), self._steps())
        record = json.loads(self._api['comment'](_clip(text, 2000),
                                                 source or ''))
        if not record.get('ok'):
            return {'ok': False, 'error': record.get('error')}
        entry['step'] = record.get('id')
        cell.step_ids.append(record.get('id'))
        return {'ok': True, 'record': record}

    def _serve_ping(self, frame, cell, entry):
        return {'ok': True}

    _HANDLERS = {
        'call': _serve_call,
        'select': _serve_select,
        'describe': _serve_describe,
        'answer': _serve_answer,
        'skill': _serve_skill,
        'note': _serve_note,
        'ping': _serve_ping,
    }

    # -- the reply -------------------------------------------------------------
    def _variables(self, claimed):
        """Variable names from the sandbox; each claimed reference is
        re-resolved here, and the text shown is the kernel's."""
        if not isinstance(claimed, dict):
            return {}
        steps = self._steps()
        goal = self.session.chain_goal

        def resolve(spelling):
            if not isinstance(spelling, str):
                raise references.RefusedReference('not a reference')
            reference = references.parse(spelling)
            return {'ref': reference.spelling(),
                    'latex': references.resolve(reference, steps, goal=goal)}
        out = {}
        for name, value in list(claimed.items())[:MAX_VARIABLES]:
            if not (isinstance(name, str) and name.isidentifier()
                    and len(name) <= 64):
                continue
            try:
                if isinstance(value, list):
                    out[name] = [resolve(item) for item in value[:30]]
                else:
                    out[name] = resolve(value)
            except Exception:       # a claim that does not resolve is dropped
                continue
        return out

    def _recorded(self, cell):
        """The steps this cell's requests recorded, read back by id."""
        wanted = set(cell.step_ids)
        out = []
        for step in self._steps():
            if step.get('id') not in wanted:
                continue
            item = {'id': step['id'], 'op': step.get('op'),
                    'input': step.get('input'), 'result': step.get('result'),
                    'check': (step.get('check') or {}).get('status')}
            if step.get('assumptions'):
                item['assumptions'] = step['assumptions']
            for key in ('refs', 'input_ref'):
                if step.get(key) is not None:
                    item[key] = step[key]
            if step.get('op') in ('comment', 'branch'):
                args = step.get('args') or {}
                item['text'] = args.get('text', args.get('reason'))
                if args.get('from'):
                    item['from'] = args['from']
            out.append(item)
        return out

    def _reply(self, cell, status, notes=(), error=None, printed='',
               variables=None, reason=None):
        reply = {
            'ok': status == COMPLETED,
            'status': status,
            'cell': cell.n,
            'steps': self._recorded(cell),
            'refusals': list(cell.refusals),
            'calls': cell.calls,
            'answer': cell.answer,
            'printed': printed or '',
            'error': error,
            'variables': variables or {},
            'stats': {
                'frames': cell.frames,
                'engine_ms': round(cell.engine_seconds * 1000, 1),
                'cell_ms': round((time.monotonic() - cell.started) * 1000,
                                 1),
                'run_calls': self.calls,
                'run_cells': self.cells,
            },
        }
        if cell.startup is not None:
            reply['stats']['startup_ms'] = round(cell.startup * 1000, 1)
        if cell.skills:
            reply['skills_loaded'] = list(cell.skills)
        if reason is not None:
            reply['reason'] = reason
        if notes:
            reply['notes'] = list(notes)
        return reply

    def _not_run(self, status, error):
        cell = _Cell(None)
        return self._reply(cell, status, error=error)
