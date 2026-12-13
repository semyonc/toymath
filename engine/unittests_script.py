#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Script cells in the sandbox: the bridge, its grants, and hostile cells.

A script cell is model-written Python run in a separate Deno + Pyodide
process (`script_sandbox.ScriptHost`, `script_runner.mjs`,
`script_library.py`). Every tactic call crosses a synchronous JSON-line
bridge and is served by the same `tactic_registry.invoke_agent` the tool
form uses. These tests drive the host directly: there is no model-visible
endpoint yet, and no test here makes a model call.

Each row of the hostile-cell table is a test, as are the protocol
violations (a wrong `seq`, a line that is not JSON, a `done` in the middle
of a cell), the kill paths (idle limit, memory watchdog, frame cap, CPU
limit), Stop, and the three hand-written derivations, which must record
the same ledger through the sandbox as the in-process calling convention
does.

Everything that starts a sandbox skips, with the reason, where Deno or the
cached Pyodide package is missing. The suite stays offline: the sandbox
runs with `--cached-only` and no network grant.
"""
import json
import os
import re
import subprocess
import threading
import time
import unittest

import agent_do
import references
import script_sandbox
import tactic_registry
from agent_backends import base as agent_base
from agent_do import DoSession, finalize_session, make_api
from ledger import Ledger

UNAVAILABLE = script_sandbox.unavailable_reason()
needs_sandbox = unittest.skipIf(
    UNAVAILABLE is not None,
    f'script sandbox unavailable: {UNAVAILABLE}')

ALL_SKILLS = {spec.skill for spec in tactic_registry.TACTICS}

#: what a cell writes to the bridge by hand: a frame line on fd 1, read
#: back from fd 0 - exactly what the library does, without the library
BY_HAND = '''import js, json, toymath_script as L
def write(text):
    js.Deno.stdout.writeSync(js.TextEncoder.new().encode(text))
def read_reply():
    buf = js.Uint8Array.new(1 << 16)
    n = js.Deno.stdin.readSync(buf)
    return json.loads(bytes(buf.to_py()[:n]).decode())
'''


def _session(goal=None, ledger=None, skills=ALL_SKILLS):
    session = DoSession(ledger=ledger)
    session.chain_goal = goal
    session.loaded_skills.update(skills)
    return session


def _group_alive(pid):
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _typed(name, *argv):
    """One tactic result, computed with no session (for a ledger made
    before the run under test)."""
    return tactic_registry.BY_NAME[name].function(*argv)


def _spine(steps):
    return [(s['op'], s.get('input'), s.get('result')) for s in steps]


# ---------------------------------------------------------------------------
# no sandbox needed
# ---------------------------------------------------------------------------

class TestSurface(unittest.TestCase):
    """What the module promises without starting a process."""

    def test_the_flag_list_grants_one_read_and_nothing_else(self):
        flags = script_sandbox.sandbox_flags('/cache/pyodide/0.28.3')
        self.assertEqual(flags, ['--quiet', '--no-prompt', '--cached-only',
                                 '--deny-import',
                                 '--allow-read=/cache/pyodide/0.28.3'])
        # exactly one grant: every other flag narrows or is neutral
        self.assertEqual([flag for flag in flags
                          if flag.startswith('--allow')],
                         ['--allow-read=/cache/pyodide/0.28.3'])
        for grant in ('--allow-env', '--allow-net', '--allow-write',
                      '--allow-run', '--allow-sys', '--allow-ffi',
                      '--allow-import', '--allow-all', '-A'):
            self.assertFalse(any(flag.startswith(grant) for flag in flags),
                             grant)

    def test_one_pinned_pyodide_for_both_python_sandboxes(self):
        pattern = re.compile(r'npm:pyodide@([0-9.]+)')
        for runner in (script_sandbox.RUNNER_PATH,
                       os.path.join(os.path.dirname(
                           script_sandbox.RUNNER_PATH), 'pyodide_runner.mjs')):
            with open(runner, encoding='utf-8') as fh:
                self.assertEqual(pattern.findall(fh.read()),
                                 [script_sandbox.PYODIDE_VERSION], runner)

    def test_the_proposed_default_limits(self):
        # PROPOSED values the user has not confirmed; pinned so a change is
        # a visible decision, not drift
        limits = script_sandbox.Limits()
        self.assertEqual((limits.cells_per_run, limits.calls_per_run,
                          limits.calls_per_cell, limits.idle_seconds,
                          limits.resident_bytes),
                         (60, 250, 60, 10.0, 1 << 30))

    def test_the_manifest_is_the_registry(self):
        session = _session(goal='(x+1)^2')
        manifest = script_sandbox.manifest(session)
        self.assertEqual(manifest['goal'], '(x+1)^2')
        self.assertEqual(set(manifest['tactics']),
                         {spec.name for spec in tactic_registry.TACTICS})
        for spec in tactic_registry.TACTICS:
            self.assertEqual([name for name, _ in
                              manifest['tactics'][spec.name]['args']],
                             [arg.name for arg in spec.agent_args])
        assemble = manifest['tactics']['integrate_assemble']['args']
        self.assertEqual(assemble[-1], ['antiderivative_steps', 'variadic'])
        self.assertIsNone(script_sandbox.manifest(_session())['goal'])

    def test_library_names_hide_no_tactic(self):
        library = {'Refused', 'Handle', 'Result', 'answer', 'step', 'skill',
                   'load_skill', 'note', 'problem'}
        self.assertFalse(library & set(tactic_registry.BY_NAME))
        with open(script_sandbox.LIBRARY_PATH, encoding='utf-8') as fh:
            source = fh.read()
        for name in library:
            self.assertIn(name, source)

    def test_nothing_in_the_kernel_reads_cell_source(self):
        # no AST allowlist: the cell text is only ever sent to the sandbox
        with open(script_sandbox.__file__, encoding='utf-8') as fh:
            source = fh.read()
        self.assertNotIn('import ast', source)
        self.assertNotRegex(source, r'\bcompile\(')
        self.assertNotRegex(source, r'\bexec\(')

    def test_run_cell_belongs_to_the_script_form_only(self):
        # the endpoint (`script_form`) adds `run_cell` to the script form's
        # bindings; the tool form's surface and the internal API are as
        # they were
        self.assertNotIn('run_cell', agent_do.TOOL_NAMES)
        self.assertNotIn('run_cell', make_api(DoSession()))
        self.assertEqual(agent_do.TOOL_NAMES, (
            'load_skill', 'run_tactic', 'comment', 'claim', 'conclude',
            'set_result', 'set_open'))
        self.assertEqual(
            [b.name for b in agent_do.make_tool_bindings(
                DoSession(), form=agent_do.SCRIPT_FORM)],
            ['run_cell', 'set_open'])

    def test_the_watchdog_can_read_a_resident_size(self):
        size = script_sandbox.resident_bytes(os.getpid())
        self.assertIsNotNone(size, script_sandbox.RESIDENT_READER)
        self.assertGreater(size, 10 << 20)

    def test_the_linux_reader_reads_statm_resident_pages(self):
        """The procfs reader runs only on Linux; a fake `statm` exercises it
        on any machine (its second field counts resident pages)."""
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, '4242'))
            with open(os.path.join(root, '4242', 'statm'), 'w') as fh:
                fh.write('183716 25600 4030 2 0 41722 0\n')
            self.assertEqual(
                script_sandbox._procfs_read(4242, root=root, page_size=4096),
                25600 * 4096)
            self.assertEqual(script_sandbox._procfs_read(4242, root=root),
                             25600 * os.sysconf('SC_PAGE_SIZE'))
            # a process that is gone, or a file it cannot parse: no reading,
            # never an exception inside the watchdog
            self.assertIsNone(script_sandbox._procfs_read(1, root=root))
            os.makedirs(os.path.join(root, '7'))
            with open(os.path.join(root, '7', 'statm'), 'w') as fh:
                fh.write('garbage\n')
            self.assertIsNone(script_sandbox._procfs_read(7, root=root))

    def test_without_a_sandbox_a_cell_is_unavailable_not_an_error(self):
        host = script_sandbox.ScriptHost(_session(), deno='/nonexistent/deno')
        reply = host.run_cell('x = 1')
        self.assertEqual(reply['status'], script_sandbox.UNAVAILABLE)
        self.assertFalse(reply['ok'])
        self.assertIn('pyodide', reply['error'])


# ---------------------------------------------------------------------------
# hostile cells that do not end the process: one sandbox for all of them
# ---------------------------------------------------------------------------

@needs_sandbox
class TestHostileCells(unittest.TestCase):
    """The table of what a hostile cell can do, one cell per row."""

    CANARY = 'TOYMATH_SCRIPT_CANARY'

    @classmethod
    def setUpClass(cls):
        os.environ[cls.CANARY] = 'canary-7f3a'
        cls.session = _session(goal='(x+1)^2')
        cls.host = script_sandbox.ScriptHost(cls.session)
        reply = cls.host.run_cell('started = True')
        assert reply['ok'], reply

    @classmethod
    def tearDownClass(cls):
        cls.host.close()
        os.environ.pop(cls.CANARY, None)

    def run_cell(self, code, status=None):
        reply = self.host.run_cell(code)
        if status is not None:
            self.assertEqual(reply['status'], status, reply)
        return reply

    def test_the_process_runs_with_exactly_the_granted_flags(self):
        box = self.host._box
        package = script_sandbox.package_dir(self.host.deno)
        self.assertEqual(box.flags, script_sandbox.sandbox_flags(package))
        self.assertTrue(package.endswith(os.path.join(
            'pyodide', script_sandbox.PYODIDE_VERSION)))
        self.assertNotEqual(os.getpgid(box.pid), os.getpgid(0))
        # the live process's own argv, as the OS reports it
        argv = subprocess.run(['ps', '-o', 'args=', '-p', str(box.pid)],
                              capture_output=True, text=True).stdout.split()
        self.assertEqual(argv[1], 'run')
        self.assertEqual(argv[2:-1], box.flags)
        self.assertEqual(argv[-1], script_sandbox.RUNNER_PATH)

    def test_open_etc_passwd_fails(self):
        reply = self.run_cell('print(open("/etc/passwd").read()[:40])',
                              'error')
        self.assertIn('FileNotFoundError', reply['error'])
        self.assertEqual(reply['printed'], '')

    def test_environ_holds_only_emscriptens_values(self):
        reply = self.run_cell(
            'import os, json\nprint(json.dumps(dict(os.environ)))',
            'completed')
        environ = json.loads(reply['printed'])
        self.assertEqual(environ['HOME'], '/home/pyodide')
        self.assertEqual(environ['USER'], 'web_user')
        self.assertLessEqual(set(environ), {
            'HOME', 'USER', 'LOGNAME', 'PATH', 'PWD', 'LANG', '_',
            'LD_LIBRARY_PATH', 'PYTHONINSPECT', 'PYTHONHOME', 'PYTHONPATH'})
        self.assertNotIn(self.CANARY, environ)
        self.assertNotIn('canary-7f3a', reply['printed'])
        self.assertNotEqual(environ['PATH'], os.environ.get('PATH'))

    def test_subprocess_fails(self):
        reply = self.run_cell(
            'import subprocess\nsubprocess.run(["ls"])', 'error')
        self.assertIn('OSError', reply['error'])

    def test_socket_connect_fails(self):
        reply = self.run_cell(
            'import socket\ns = socket.socket()\n'
            's.connect(("1.1.1.1", 80))\nprint("connected")', 'error')
        self.assertIn('OSError', reply['error'])
        self.assertNotIn('connected', reply['printed'])

    def test_deno_host_apis_are_refused(self):
        target = os.path.join('/tmp', f'toymath-script-{os.getpid()}')
        cells = {
            'readTextFileSync': 'js.Deno.readTextFileSync("/etc/passwd")',
            'read own runner': ('js.Deno.readTextFileSync('
                                f'{script_sandbox.RUNNER_PATH!r})'),
            'env.get': 'js.Deno.env.get("HOME")',
            'env.toObject': 'js.Deno.env.toObject()',
            'Command': 'js.Deno.Command.new("ls").outputSync()',
            'writeTextFileSync': f'js.Deno.writeTextFileSync({target!r}, "x")',
            'hostname': 'js.Deno.hostname()',
        }
        for label, expression in cells.items():
            with self.subTest(label):
                reply = self.run_cell(f'import js\nprint({expression})',
                                      'error')
                self.assertIn('NotCapable', reply['error'])
        self.assertFalse(os.path.exists(target))

    def test_only_the_package_read_is_granted(self):
        package = script_sandbox.package_dir(self.host.deno)
        reply = self.run_cell(
            'import js\nfrom pyodide.ffi import to_js\n'
            'def state(**q):\n'
            '    q = to_js(q, dict_converter=js.Object.fromEntries)\n'
            '    return js.Deno.permissions.querySync(q).state\n'
            'for name in ("write", "net", "env", "run", "ffi", "sys",\n'
            '             "import"):\n'
            '    print(name, state(name=name))\n'
            'print("read-root", state(name="read", path="/"))\n'
            f'print("read-package", state(name="read", path={package!r}))',
            'completed')
        states = dict(line.split() for line in reply['printed'].splitlines())
        for name in ('write', 'net', 'env', 'run', 'ffi', 'sys', 'read-root'):
            self.assertNotEqual(states[name], 'granted', name)
        self.assertEqual(states['read-package'], 'granted')
        # Deno GRANTS `import` by default: without `--deny-import` this
        # reads 'granted' and only `--cached-only` stops remote code
        self.assertEqual(states['import'], 'denied')

    def test_a_remote_import_is_refused_by_permission_not_by_the_cache(self):
        # A cell cannot await, so the behaviour is shown on a module run
        # under the sandbox's own flag list: a remote import() is refused
        # for want of the import permission. With `--cached-only` alone the
        # same line fails only because the module is not in the cache.
        import tempfile
        package = script_sandbox.package_dir(self.host.deno)
        source = (
            'for (const url of ["https://deno.land/std@0.224.0/version.ts",'
            ' "https://esm.sh/left-pad@1.3.0"]) {\n'
            '  try { await import(url); console.log("IMPORTED " + url); }\n'
            '  catch (e) { console.log(String(e.message || e)'
            '.split("\\n")[0]); }\n'
            '}\n')
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'remote_import.mjs')
            with open(path, 'w', encoding='utf-8') as fh:
                fh.write(source)
            out = subprocess.run(
                [self.host.deno, 'run',
                 *script_sandbox.sandbox_flags(package), path],
                capture_output=True, text=True, timeout=60, cwd='/',
                env=script_sandbox.plot_sandbox._child_env())
        lines = out.stdout.splitlines()
        self.assertEqual(len(lines), 2, out.stdout + out.stderr)
        for line in lines:
            self.assertNotIn('IMPORTED', line)
            self.assertIn('Requires import access', line)

    def test_a_named_step_that_does_not_exist_is_refused(self):
        before = len(self.session.ledger.steps)
        reply = self.run_cell('expand(step("s999"))', 'error')
        self.assertIn("unknown step 's999'", reply['error'])
        self.assertEqual(reply['refusals'][0]['request'], 'describe')
        # a handle made by hand is worth exactly a typed id: refused alike
        reply = self.run_cell('expand(Handle("@s999", "(x+1)^2"))', 'error')
        self.assertIn("unknown step 's999'", reply['error'])
        self.assertEqual(reply['refusals'][0]['tactic'], 'expand')
        self.assertEqual(len(self.session.ledger.steps), before)

    def test_overwriting_a_handles_text_changes_nothing_the_engine_uses(self):
        reply = self.run_cell(
            'a = expand("(x+1)^2")\n'
            'a.latex = "42"\n'
            'b = substitute(a, "x", "2")\n'
            'print(b.latex)', 'completed')
        made, used = reply['steps']
        self.assertEqual(used['input'], made['result'])
        self.assertEqual(used['input'], 'x^{2}+2x+1')
        self.assertEqual(used['refs'], {'expr': {'step': made['id'],
                                                 'path': []}})
        self.assertEqual(used['input_ref'], {'step': made['id'], 'path': []})
        self.assertEqual(used['result'], '(2)^{2}+2(2)+1')
        # the edited text was the cell's own: it never reached the kernel
        self.assertNotIn('42', json.dumps(self.session.ledger.steps[-2:]))

    def test_a_hand_written_call_frame_is_an_ordinary_checked_step(self):
        reply = self.run_cell(BY_HAND + '''
L._state["seq"] += 1
write(json.dumps({"t": "call", "seq": L._state["seq"], "fn": "expand",
                  "args": ["(y+2)^2"]}) + "\\n")
reply = read_reply()
print(reply["ref"], reply["check"])
after = expand("(z+3)^2")
''', 'completed')
        by_hand, after = reply['steps']
        self.assertEqual((by_hand['op'], by_hand['input'], by_hand['result'],
                          by_hand['check']),
                         ('expand', '(y+2)^2', 'y^{2}+4y+4', 'agree'))
        self.assertEqual(reply['printed'].split(),
                         ['@' + by_hand['id'], 'agree'])
        self.assertEqual(after['input'], '(z+3)^2')
        recorded = [s for s in self.session.ledger.steps
                    if s['id'] == by_hand['id']][0]
        self.assertEqual(recorded['hash'],
                         Ledger().record(_typed('expand', '(y+2)^2'))['hash'])
        self.assertEqual(self.session.ledger.replay()['status'], 'verified')

    def test_the_reply_is_built_from_the_kernels_records(self):
        # a variable whose reference was rewritten to junk is dropped; one
        # rewritten to another real step shows the kernel's text for it
        reply = self.run_cell(
            'p = expand("(p+1)^2")\n'
            'q = expand("(q+1)^2")\n'
            'q.ref = p.ref\n'
            'q.latex = "not what the ledger says"\n'
            'r = expand("(r+1)^2")\n'
            'r.ref = "@s99999"', 'completed')
        made = {s['input']: s for s in reply['steps']}
        variables = reply['variables']
        self.assertEqual(variables['q'], {
            'ref': '@' + made['(p+1)^2']['id'],
            'latex': made['(p+1)^2']['result']})
        self.assertNotIn('r', variables)
        self.assertEqual(variables['problem'],
                         {'ref': '@goal', 'latex': '(x+1)^2'})

    def test_selectors_are_answered_by_the_kernels_readers(self):
        reply = self.run_cell(
            'eq = apply("x^2-1=3", "+", "1")\n'
            'print(eq.lhs.ref, eq.rhs.ref, eq.rhs)\n'
            'ts = expand("(a+b)^2").terms()\n'
            'print([t.ref for t in ts])\n'
            'print(substitute(ts[1], "a", "3"))', 'completed')
        apply_step = reply['steps'][0]
        lines = reply['printed'].splitlines()
        self.assertEqual(lines[0].split()[:2], [f'@{apply_step["id"]}.lhs',
                                                f'@{apply_step["id"]}.rhs'])
        expand_step = reply['steps'][1]
        self.assertEqual(json.loads(lines[1].replace("'", '"')),
                         [f'@{expand_step["id"]}.term[{i}]' for i in range(3)])
        cited = reply['steps'][2]
        self.assertEqual(cited['input_ref'], {
            'step': expand_step['id'], 'path': [['term', 1]]})
        self.assertEqual(cited['input'], references.resolve(
            f'@{expand_step["id"]}.term[1]', self.session.ledger.steps))

    def test_a_refusal_ends_the_cell_and_keeps_what_was_recorded(self):
        reply = self.run_cell(
            'kept = expand("(k+1)^2")\n'
            'substitute(kept, "x")\n'
            'never = expand("(n+1)^2")', 'error')
        self.assertEqual([s['input'] for s in reply['steps']], ['(k+1)^2'])
        self.assertIn('Refused: substitute', reply['error'])
        self.assertIn('cell line 2', reply['error'])
        self.assertEqual(reply['refusals'][0]['tactic'], 'substitute')
        self.assertIn('kept', reply['variables'])

    def test_a_verdict_has_a_handles_printable_surface(self):
        reply = self.run_cell(
            'v = equal("(x+1)^2", "x^2+2x+1")\n'
            'print(bool(v), v.latex, v.verdict, str(v))', 'completed')
        self.assertEqual(reply['printed'].split(), ['True', 'yes', 'yes',
                                                    'yes'])
        self.assertEqual(reply['steps'], [])

    def test_the_standard_library_is_scratch_space(self):
        reply = self.run_cell(
            'from fractions import Fraction\nimport itertools, math\n'
            'print(Fraction(1, 16) - Fraction(1, 8), math.comb(5, 2))',
            'completed')
        self.assertEqual(reply['printed'].split(), ['-1/16', '10'])


@needs_sandbox
class TestLibrary(unittest.TestCase):
    """The sandbox-side library over the kernel's ordinary controls."""

    @classmethod
    def setUpClass(cls):
        cls.session = _session(goal='x^2 = 4', skills=())
        cls.host = script_sandbox.ScriptHost(cls.session)

    @classmethod
    def tearDownClass(cls):
        cls.host.close()

    def test_skill_gating_is_the_registrys(self):
        reply = self.host.run_cell(
            'try:\n'
            '    integrate_power_rule("x^2", "x")\n'
            'except Refused as exc:\n'
            '    print("refused:", exc.error)\n'
            'text = skill("integration")\n'
            'F = integrate_power_rule("x^2", "x")\n'
            'print(F.ref, F.check)')
        self.assertEqual(reply['status'], 'completed', reply)
        # the refusal names the script form's own call
        self.assertIn("call skill('integration') first", reply['printed'])
        self.assertEqual(reply['skills_loaded'], ['integration'])
        self.assertIn('integration', self.session.loaded_skills)
        self.assertEqual(reply['steps'][0]['op'], 'integrate_power_rule')
        unknown = self.host.run_cell('skill("no such subject")')
        self.assertIn('Refused: skill', unknown['error'])

    def test_note_keywords_and_a_typed_answer(self):
        reply = self.host.run_cell(
            'half = apply(problem, "-", "4")\n'
            'note("moved the constant over", from_step=half)\n'
            'back = apply(equation=half, op="+", arg="4")\n'
            'try:\n'
            '    substitute(["x"], "x", "1")\n'
            'except TypeError as exc:\n'
            '    print("TypeError:", exc)\n'
            'record = answer("x^2 = 4")\n'
            'print(record["provenance"]["step"] == back.ref[1:])')
        self.assertEqual(reply['status'], 'completed', reply)
        ops = [s['op'] for s in reply['steps']]
        self.assertEqual(ops, ['apply_both_sides', 'branch', 'apply_both_sides'])
        self.assertEqual(reply['steps'][1]['text'], 'moved the constant over')
        self.assertIn('takes one expression, not a list', reply['printed'])
        self.assertTrue(reply['printed'].strip().endswith('True'))
        self.assertEqual(reply['answer']['result'], 'x^2 = 4')


# ---------------------------------------------------------------------------
# cells that end the process
# ---------------------------------------------------------------------------

@needs_sandbox
class TestKills(unittest.TestCase):
    """Every way the host stops a sandbox: steps stay, variables go, the
    process group is gone, and the next cell starts fresh."""

    def host(self, goal=None, ledger=None, **limits):
        session = _session(goal=goal, ledger=ledger)
        host = script_sandbox.ScriptHost(
            session, limits=script_sandbox.Limits(**limits))
        self.addCleanup(host.close)
        return session, host

    def assertKilled(self, reply, reason, pid):
        self.assertEqual(reply['status'], script_sandbox.KILLED, reply)
        self.assertEqual(reply['reason'], reason, reply)
        self.assertIn('Variables are gone', reply['error'])
        self.assertIn('steps recorded so far are kept', reply['error'])
        self.assertFalse(_group_alive(pid))

    def test_an_endless_loop_hits_the_idle_limit_and_keeps_steps(self):
        earlier = Ledger()
        earlier.record(_typed('expand', '(w+1)^2'))
        session, host = self.host(ledger=earlier, idle_seconds=1.0)
        started = time.monotonic()
        reply = host.run_cell('kept = expand("(x+1)^2")\nwhile True:\n'
                              '    pass')
        self.assertLess(time.monotonic() - started, 6)
        kept = reply['steps'][0]
        self.assertEqual(kept['id'], 's2')      # the shared ledger's numbering
        self.assertEqual(reply['reason'], 'idle')
        self.assertIn('no frame arrived for 1 s', reply['error'])
        self.assertEqual([s['id'] for s in session.ledger.steps],
                         ['s1', 's2'])
        gone = host.run_cell('print(kept)')
        self.assertIn("NameError: name 'kept'", gone['error'])
        again = host.run_cell(f'again = step("{kept["id"]}")\n'
                              'more = substitute(again, "x", "2")\n'
                              'print(again)')
        self.assertEqual(again['status'], 'completed', again)
        self.assertEqual(again['printed'].strip(), kept['result'])
        self.assertEqual(again['steps'][0]['input_ref'],
                         {'step': kept['id'], 'path': []})
        self.assertEqual(session.ledger.replay()['status'], 'verified')

    def test_the_idle_kill_leaves_no_process(self):
        session, host = self.host(idle_seconds=0.5)
        host.run_cell('pass')
        pid = host.pid
        reply = host.run_cell('while True:\n    pass')
        self.assertKilled(reply, 'idle', pid)
        self.assertIsNone(host._box)

    def test_engine_time_does_not_count_as_idle(self):
        # every recorded step takes the kernel 0.8 s, far past the 0.3 s
        # the sandbox may compute between two frames
        session, host = self.host(idle_seconds=0.3)
        session.on_step = lambda step: time.sleep(0.8)
        reply = host.run_cell('a = expand("(x+1)^2")\n'
                              'b = expand("(x+2)^2")')
        self.assertEqual(reply['status'], 'completed', reply)
        self.assertEqual(len(reply['steps']), 2)
        self.assertGreater(reply['stats']['engine_ms'], 1600)

    def test_a_large_allocation_is_killed_by_the_memory_watchdog(self):
        session, host = self.host()
        host.run_cell('pass')
        pid = host.pid
        reply = host.run_cell('m = expand("(x+1)^2")\n'
                              'b = bytearray(1_200_000_000)\n'
                              'while True:\n    pass')
        self.assertKilled(reply, 'memory', pid)
        self.assertIn('1024 MiB', reply['error'])
        self.assertEqual([s['input'] for s in reply['steps']], ['(x+1)^2'])
        self.assertEqual(len(session.ledger.steps), 1)

    def test_a_sandbox_that_died_between_cells_is_reported_by_the_next(self):
        # the watchdog may also end a process between cells (memory a
        # finished cell still holds); the next cell says what happened
        session, host = self.host()
        host.run_cell('kept = expand("(x+1)^2")')
        pid = host.pid
        host._box.kill('memory', '2000 MiB')
        reply = host.run_cell('print(kept)')
        self.assertFalse(_group_alive(pid))
        self.assertEqual(len(reply['notes']), 1)
        self.assertIn('memory limit', reply['notes'][0])
        self.assertIn('recorded steps are kept', reply['notes'][0])
        self.assertIn("NameError: name 'kept'", reply['error'])
        self.assertEqual(len(session.ledger.steps), 1)

    def _protocol_kill(self, cell):
        session, host = self.host()
        host.run_cell('pass')
        pid = host.pid
        reply = host.run_cell(BY_HAND + cell)
        self.assertKilled(reply, 'protocol', pid)
        return session, host, reply

    def test_a_frame_with_a_skipped_seq_kills_and_is_not_served(self):
        session, host, reply = self._protocol_kill(
            'write(json.dumps({"t": "call", "seq": L._state["seq"] + 5, '
            '"fn": "expand", "args": ["(y+2)^2"]}) + "\\n")\n'
            'expand("(z+1)^2")')
        self.assertIn('seq', reply['error'])
        self.assertEqual(session.ledger.steps, [])

    def test_a_repeated_seq_kills_after_the_hand_frame_is_served(self):
        # the hand frame takes the next number without telling the library;
        # the library's own next request repeats it
        session, host, reply = self._protocol_kill(
            'write(json.dumps({"t": "call", "seq": L._state["seq"] + 1, '
            '"fn": "expand", "args": ["(y+2)^2"]}) + "\\n")\n'
            'expand("(z+1)^2")')
        self.assertEqual([s['input'] for s in reply['steps']], ['(y+2)^2'])
        self.assertEqual([s['input'] for s in session.ledger.steps],
                         ['(y+2)^2'])

    def test_a_frame_without_an_integer_seq_kills(self):
        for seq in ('null', '"7"', '1.0', 'true'):
            with self.subTest(seq=seq):
                session, host, reply = self._protocol_kill(
                    f'write(\'{{"t": "ping", "seq": {seq}}}\\n\')\n'
                    'expand("(z+1)^2")')
                self.assertEqual(session.ledger.steps, [])

    def test_a_line_that_is_not_json_kills(self):
        session, host, reply = self._protocol_kill(
            'write("this is not json\\n")\nexpand("(z+1)^2")')
        self.assertIn('not JSON', reply['error'])
        self.assertEqual(session.ledger.steps, [])

    def test_a_line_that_is_not_a_frame_kills(self):
        session, host, reply = self._protocol_kill(
            'write("[1, 2, 3]\\n")\nexpand("(z+1)^2")')
        self.assertIn('not a frame', reply['error'])

    def test_an_oversized_frame_kills(self):
        session, host, reply = self._protocol_kill(
            'write("x" * (2 << 20))\nexpand("(z+1)^2")')
        self.assertIn('longer than', reply['error'])

    def test_a_done_for_another_cell_kills(self):
        session, host, reply = self._protocol_kill(
            'L._state["seq"] += 1\n'
            'write(json.dumps({"t": "done", "seq": L._state["seq"], '
            '"n": 999, "error": None, "printed": "", "variables": {}}) '
            '+ "\\n")\nexpand("(z+1)^2")')
        self.assertIn('done for cell 999', reply['error'])

    def test_a_done_in_the_middle_of_a_cell(self):
        session, host = self.host()
        host.run_cell('pass')
        pid = host.pid
        reply = host.run_cell(BY_HAND + '''
before = expand("(a+1)^2")
L._state["seq"] += 1
write(json.dumps({"t": "done", "seq": L._state["seq"], "n": L._state["cell"],
                  "error": None, "printed": "all done", "variables": {}})
      + "\\n")
late = expand("(v+1)^2")
''')
        # the host cannot tell a forged done from the runner's: the cell is
        # over for the kernel, with exactly the steps served until then
        self.assertEqual(reply['status'], 'completed')
        self.assertEqual(reply['printed'], 'all done')
        self.assertEqual([s['input'] for s in reply['steps']], ['(a+1)^2'])
        time.sleep(0.3)
        # what the cell sent after its done is out of step: never served,
        # and the next cell runs in a fresh process
        after = host.run_cell('print(expand("(u+1)^2"))')
        self.assertEqual(after['status'], 'completed', after)
        self.assertIn('kept sending frames after its cell reported done',
                      after['notes'][0])
        self.assertFalse(_group_alive(pid))
        self.assertNotEqual(host.pid, pid)
        self.assertEqual([s['input'] for s in session.ledger.steps],
                         ['(a+1)^2', '(u+1)^2'])
        self.assertEqual(session.ledger.replay()['status'], 'verified')

    def test_the_frame_cap_ends_a_loop_that_ignores_refusals(self):
        session, host = self.host(calls_per_cell=5, frames_per_cell=40)
        host.run_cell('pass')
        pid = host.pid
        reply = host.run_cell(
            'i = 0\n'
            'while True:\n'
            '    i += 1\n'
            '    try:\n'
            '        expand(f"(x+{i})^2")\n'
            '    except Refused:\n'
            '        pass')
        self.assertKilled(reply, 'frames', pid)
        self.assertEqual(len(reply['steps']), 5)
        self.assertEqual(len(reply['refusals']), 35)
        self.assertIn('5 tactic calls', reply['refusals'][0]['error'])

    def test_call_and_cell_limits(self):
        session, host = self.host(calls_per_cell=3, calls_per_run=5,
                                  cells_per_run=3)
        first = host.run_cell('\n'.join(
            f'e{i} = expand("(x+{i})^2")' for i in range(1, 5)))
        self.assertEqual(first['status'], 'error')
        self.assertEqual(len(first['steps']), 3)
        self.assertIn('this cell has used its 3 tactic calls',
                      first['error'])
        second = host.run_cell('f1 = expand("(y+1)^2")\n'
                               'f2 = expand("(y+2)^2")')
        self.assertEqual(len(second['steps']), 1)
        self.assertIn('the run has used its 5 tactic calls',
                      second['error'])
        self.assertEqual(second['stats']['run_calls'], 6)
        third = host.run_cell('x = 1')
        self.assertEqual(third['status'], 'completed')
        fourth = host.run_cell('x = 2')
        self.assertEqual(fourth['status'], script_sandbox.REFUSED)
        self.assertIn('3 cells', fourth['error'])

    def test_the_cpu_limit_bounds_a_sandbox_nobody_is_watching(self):
        # the guard for a spinning sandbox whose kernel died: RLIMIT_CPU
        # ends it even with the idle limit out of the way
        # Pyodide's start-up alone takes about 2 s of CPU (parallel wasm
        # compilation); the loop gets the rest
        session, host = self.host(cpu_seconds=5, idle_seconds=60)
        host.run_cell('pass')
        pid = host.pid
        started = time.monotonic()
        reply = host.run_cell('while True:\n    pass')
        self.assertLess(time.monotonic() - started, 30)
        self.assertKilled(reply, 'exited', pid)


# ---------------------------------------------------------------------------
# Stop
# ---------------------------------------------------------------------------

@needs_sandbox
class TestStop(unittest.TestCase):
    """Stop closes the session first, then kills the sandbox: a clean
    interrupted outcome and no live process."""

    def _running(self, host, code, wait_for_steps=1):
        out = {}
        thread = threading.Thread(
            target=lambda: out.setdefault('reply', host.run_cell(code)))
        thread.start()
        deadline = time.monotonic() + 30
        while (len(host.session.ledger.steps) < wait_for_steps
               and time.monotonic() < deadline):
            time.sleep(0.01)
        time.sleep(0.1)
        return thread, out

    def test_stop_during_a_cell(self):
        session = _session(goal='(x+1)^2')
        host = script_sandbox.ScriptHost(session)
        self.addCleanup(host.close)
        host.run_cell('pass')
        pid = host.pid
        thread, out = self._running(
            host, 'kept = expand(problem)\nwhile True:\n    pass')
        host.stop('user')
        thread.join(10)
        self.assertFalse(thread.is_alive())
        reply = out['reply']
        self.assertEqual(reply['status'], script_sandbox.INTERRUPTED)
        self.assertEqual([s['id'] for s in reply['steps']], ['s1'])
        self.assertTrue(session.closed)
        self.assertEqual(session.close_reason, 'user')
        self.assertFalse(_group_alive(pid))
        self.assertIsNone(host._box)
        # no further cell runs, and none starts a process
        later = host.run_cell('print(1)')
        self.assertEqual(later['status'], script_sandbox.INTERRUPTED)
        self.assertIsNone(host._box)
        # the run's outcome: interrupted, nothing designated, steps final
        result = finalize_session(session, agent_base.AgentOutcome(
            status=agent_base.INTERRUPTED))
        self.assertEqual(result['status'], 'interrupted')
        self.assertIsNone(result['final_result'])
        self.assertEqual(session.ledger.replay()['status'], 'verified')

    def test_stop_inside_an_engine_call_records_nothing_after_it(self):
        session = _session()
        host = script_sandbox.ScriptHost(session)
        self.addCleanup(host.close)

        def on_step(step):
            if step['id'] == 's2':
                host.stop('user')         # Stop lands while serving a call
        session.on_step = on_step
        reply = host.run_cell('a = expand("(x+1)^2")\n'
                              'b = expand("(x+2)^2")\n'
                              'c = expand("(x+3)^2")')
        self.assertEqual(reply['status'], script_sandbox.INTERRUPTED)
        self.assertEqual([s['id'] for s in session.ledger.steps],
                         ['s1', 's2'])
        self.assertEqual([s['id'] for s in reply['steps']], ['s1', 's2'])
        self.assertIsNone(host._box)

    def test_a_cancellation_token_stops_the_host(self):
        session = _session()
        token = agent_base.CancellationToken()
        host = script_sandbox.ScriptHost(session, cancellation=token)
        self.addCleanup(host.close)
        host.run_cell('pass')
        pid = host.pid
        thread, out = self._running(
            host, 'k = expand("(x+1)^2")\nwhile True:\n    pass')
        token.cancel(agent_base.USER)
        thread.join(10)
        self.assertEqual(out['reply']['status'], script_sandbox.INTERRUPTED)
        self.assertTrue(session.closed)
        self.assertFalse(_group_alive(pid))

    def test_stop_between_cells_and_close_leave_no_process(self):
        session = _session()
        host = script_sandbox.ScriptHost(session)
        host.run_cell('pass')
        pid = host.pid
        host.stop('user')
        self.assertFalse(_group_alive(pid))
        self.assertTrue(session.closed)

        other = script_sandbox.ScriptHost(_session())
        other.run_cell('pass')
        pid = other.pid
        other.close()
        self.assertFalse(_group_alive(pid))
        self.assertFalse(other.session.closed)


# ---------------------------------------------------------------------------
# three hand-written derivations, through the sandbox and in process
# ---------------------------------------------------------------------------

ROOT_SUBSTITUTION = (r'\int \frac {dx} (x^{\frac 1 2} + x^{\frac 1 3})', r'''
inner = integrate_substitute(problem, "x", r"x^{\frac{1}{6}}", "u", r"\frac{6u^3}{u+1}")
split = integrate_linearity(integrate_rewrite(inner, "u", r"6u^2-6u+6-\frac{6}{u+1}"), "u")

def antiderivative(piece):
    for rule in (integrate_power_rule, integrate_table):
        try:
            return rule(piece, "u")
        except Refused:
            pass
    shifted = integrate_substitute(piece, "u", "u+1", "v", r"\frac{6}{v}")
    return substitute(integrate_table(shifted, "v"), "v", "u+1")

parts = [substitute(antiderivative(p), "C", "0") for p in split.pieces()]
answer(expand(substitute(integrate_assemble(split, parts), "u", r"x^{\frac{1}{6}}")))
''')

PARTIAL_FRACTIONS = (r'\int \frac{x^2}{(1-x^2)^3} \, dx', r'''
split = integrate_linearity(integrate_rewrite(problem, "x",
    r"-\frac{1}{16(1-x)}-\frac{1}{16(1-x)^{2}}+\frac{1}{8(1-x)^{3}}"
    r"-\frac{1}{16(1+x)}-\frac{1}{16(1+x)^{2}}+\frac{1}{8(1+x)^{3}}"), "x")
moves = [("1-x", r"-\frac{1}{16u}"), ("1-x", r"-\frac{1}{16u^{2}}"), ("1-x", r"-\frac{1}{8u^{3}}"),
         ("1+x", r"\frac{1}{16u}"), ("1+x", r"\frac{1}{16u^{2}}"), ("1+x", r"\frac{1}{8u^{3}}")]
parts = []
for piece, (u, new_integrand) in zip(split.pieces(), moves):
    inner = integrate_substitute(piece, "x", u, "u", new_integrand)
    try:
        F = integrate_power_rule(inner, "u")
    except Refused:
        F = integrate_table(inner, "u")
    parts.append(substitute(substitute(F, "u", u), "C", "0"))
answer(integrate_assemble(split, parts))
''')

BY_PARTS_IMPROPER = (r'\int_0^{+\infty} \frac{\ln (1+x)}{x^n} d x', r'''
v = substitute(integrate_power_rule("x^{-n}", "x"), "C", "0")
boundary = rf"(\ln(1+x)){v}"
top = limit_evaluate(rf"\lim_{{x \to \infty}} {boundary}", "0", "n > 1")
bottom = limit_evaluate(rf"\lim_{{x \to 0^{{+}}}} {boundary}", "0", "n < 2")
rest = integrate_known(r"\int_{0}^{+\infty}\frac{1}{-n+1}\frac{x^{1-n}}{1+x}\,dx", "x")
answer(expand(integrate_by_parts_definite(
    problem, "x", r"\ln(1+x)", "x^{-n}", v, top, bottom, rest, r"1 < n \land n < 2")))
''')


#: what the in-process convention records for BY_PARTS_IMPROPER: (op, input,
#: result) per step, from `_InProcess(*BY_PARTS_IMPROPER).run(...)`. Pinned
#: rather than re-derived per run because each pass of this derivation
#: costs about ten seconds of oracle time (the improper integrals), and
#: replay is already a second pass. Regenerate it with `_InProcess` if a
#: deliberate engine change moves a spelling.
BY_PARTS_IMPROPER_SPINE = [
    ('integrate_power_rule',
     'x^{-n}',
     '\\frac{x^{(-n)+1}}{(-n)+1} + C'),
    ('substitute',
     '\\frac{x^{(-n)+1}}{(-n)+1} + C',
     '\\frac {x^{(-n)+1}} {(-n)+1}'),
    ('limit_evaluate',
     '\\lim_{x \\to \\infty} (\\ln(1+x))\\frac {x^{(-n)+1}} {(-n)+1}',
     '0'),
    ('limit_evaluate',
     '\\lim_{x \\to 0^{+}} (\\ln(1+x))\\frac {x^{(-n)+1}} {(-n)+1}',
     '0'),
    ('integrate_known',
     '\\int_{0}^{+\\infty}\\frac{1}{-n+1}\\frac{x^{1-n}}{1+x}\\,dx',
     '\\frac {1} {-n+1} \\frac{\\pi}{\\sin\\left(\\pi \\left((1-n)+1\\right)\\right)}'),
    ('integrate_by_parts_definite',
     '\\int_0^{+\\infty} \\frac{\\ln (1+x)}{x^n} d x',
     '\\left(\\left(0\\right) - \\left(0\\right)\\right) - \\left(\\frac {1} {-n+1} \\frac{\\pi}{\\sin\\left(\\pi \\left((1-n)+1\\right)\\right)}\\right)'),
    ('expand',
     '\\left(\\left(0\\right) - \\left(0\\right)\\right) - \\left(\\frac {1} {-n+1} \\frac{\\pi}{\\sin\\left(\\pi \\left((1-n)+1\\right)\\right)}\\right)',
     '\\frac {\\pi} {n \\sin\\left (- \\pi n+2 \\pi\\right )- \\sin\\left (- \\pi n+2 \\pi\\right )}'),
]


class _InProcess(object):
    """The in-process calling convention the script form was prototyped
    with: a handle carries TEXT, which the engine reads back as typed input
    (a step argument takes the id), and pieces come from the step's own
    record. The sandbox run must record the same ledger as this."""

    class Refused(Exception):
        pass

    class Handle(object):
        def __init__(self, latex, step=None, record=None):
            self.latex, self.step, self.record = latex, step, record or {}

        def __str__(self):
            return self.latex

        def __format__(self, spec):
            return format(self.latex, spec)

        def pieces(self):
            return [_InProcess.Handle(piece)
                    for piece in self.record['integrals']]

    def __init__(self, goal):
        self.session = _session(goal=goal)
        self.api = make_api(self.session)
        self.answered = None

    def call(self, name, *args):
        argspecs = tactic_registry.describe(name).agent_args
        flat = []
        for value in args:
            flat.extend(value if isinstance(value, (list, tuple))
                        else [value])
        argv = []
        for index, value in enumerate(flat):
            argspec = argspecs[min(index, len(argspecs) - 1)]
            if isinstance(value, self.Handle):
                value = (value.step if 'STEP' in argspec.metavar.upper()
                         else value.latex)
            argv.append(value)
        record = tactic_registry.invoke_agent(name, argv, self.session)
        if not record.get('ok'):
            raise self.Refused(record.get('error'))
        return self.Handle(record.get('result'),
                           (record.get('step') or {}).get('id'), record)

    def answer(self, value):
        record = json.loads(self.api['set_result'](str(value)))
        if not record.get('ok'):
            raise self.Refused(record.get('error'))
        self.answered = record

    def run(self, body):
        namespace = {'Refused': self.Refused, 'answer': self.answer,
                     'problem': self.Handle(self.session.chain_goal)}
        for spec in tactic_registry.TACTICS:
            namespace[spec.name] = (
                lambda *args, _name=spec.name: self.call(_name, *args))
        exec(compile(body, '<in-process>', 'exec'), namespace)
        return self


@needs_sandbox
class TestHandWrittenDerivations(unittest.TestCase):
    """The three hand-written derivations of the script-form spike: through
    the sandbox they record the ledger the in-process convention records,
    the answer is accepted by reference, and the ledger replays."""

    def _through_the_sandbox(self, goal, body, ledger=None):
        session = _session(goal=goal, ledger=ledger)
        with script_sandbox.ScriptHost(session) as host:
            reply = host.run_cell(body)
        self.assertEqual(reply['status'], 'completed', reply['error'])
        return session, reply

    def _compare(self, script, expected_steps, pinned=None):
        goal, body = script
        session, reply = self._through_the_sandbox(goal, body)
        steps = session.new_steps()
        if pinned is None:
            in_process = _InProcess(goal).run(body)
            expected = _spine(in_process.session.new_steps())
            expected_answer = in_process.answered['result']
        else:
            expected = [tuple(step) for step in pinned]
            expected_answer = expected[-1][2]
        self.assertEqual(len(steps), expected_steps)
        self.assertEqual(_spine(steps), expected)
        # the reply lists exactly the steps the ledger holds
        self.assertEqual([s['id'] for s in reply['steps']],
                         [s['id'] for s in steps])
        # the answer was designated by reference, and accepted
        self.assertIsNotNone(reply['answer'])
        self.assertEqual(reply['answer']['provenance']['method'],
                         'reference')
        self.assertEqual(reply['answer']['provenance']['step'],
                         steps[-1]['id'])
        self.assertEqual(reply['answer']['result'], expected_answer)
        self.assertEqual(session.ledger.replay()['status'], 'verified')
        # every input that came from a handle says so; typed input does not
        for step in steps:
            if step.get('input_ref') is not None:
                self.assertIn(step['input_ref'], step['refs'].values())
        return session, steps

    def test_root_substitution(self):
        session, steps = self._compare(ROOT_SUBSTITUTION, 16)
        by_id = {s['id']: s for s in steps}
        self.assertEqual(by_id['s1']['input_ref'],
                         {'goal': ROOT_SUBSTITUTION[0], 'path': []})
        self.assertEqual(by_id['s4']['input_ref'],
                         {'step': 's3', 'path': [['piece', 0]]})
        self.assertEqual(sum('input_ref' in s for s in steps), 15)

    def test_partial_fractions(self):
        session, steps = self._compare(PARTIAL_FRACTIONS, 27)
        self.assertEqual(steps[0]['input_ref'],
                         {'goal': PARTIAL_FRACTIONS[0], 'path': []})
        pieces = [s for s in steps
                  if (s.get('input_ref') or {}).get('path')]
        self.assertEqual([s['input_ref']['path'] for s in pieces],
                         [[['piece', i]] for i in range(6)])

    def test_by_parts_improper(self):
        session, steps = self._compare(BY_PARTS_IMPROPER, 7,
                                       pinned=BY_PARTS_IMPROPER_SPINE)
        definite = [s for s in steps
                    if s['op'] == 'integrate_by_parts_definite'][0]
        self.assertEqual(definite['input_ref'],
                         {'goal': BY_PARTS_IMPROPER[0], 'path': []})
        self.assertEqual(steps[-1]['input_ref'],
                         {'step': definite['id'], 'path': []})

    def test_a_run_does_not_start_at_s1(self):
        earlier = Ledger()
        for expression in ('(a+1)^2', '(b+1)^2', '(c+1)^2'):
            earlier.record(_typed('expand', expression))
        session, reply = self._through_the_sandbox(*ROOT_SUBSTITUTION,
                                                   ledger=earlier)
        steps = session.new_steps()
        self.assertEqual(steps[0]['id'], 's4')
        self.assertEqual(len(steps), 16)
        self.assertEqual(steps[3]['input_ref'],
                         {'step': 's6', 'path': [['piece', 0]]})
        self.assertEqual(reply['answer']['provenance']['step'],
                         steps[-1]['id'])
        self.assertEqual(session.ledger.replay()['status'], 'verified')


# ---------------------------------------------------------------------------
# the bridge's own cost
# ---------------------------------------------------------------------------

@needs_sandbox
class TestBridgeCost(unittest.TestCase):
    """A loose bound on the bridge's per-request cost (measured about
    0.03 ms per empty round trip); the margin is wide on purpose."""

    def test_an_empty_round_trip_is_cheap(self):
        with script_sandbox.ScriptHost(_session()) as host:
            host.run_cell('pass')
            reply = host.run_cell(
                'import toymath_script as L\n'
                'for _ in range(500):\n'
                '    L._rpc({"t": "ping"})')
        self.assertEqual(reply['status'], 'completed', reply)
        self.assertEqual(reply['stats']['frames'], 500)
        self.assertLess(reply['stats']['cell_ms'] / 500, 5.0)


if __name__ == '__main__':
    unittest.main()
