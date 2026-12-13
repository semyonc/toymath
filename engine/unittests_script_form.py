#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""The script form of a do! run: its tools, prompt, cell reply and lifecycle.

In the script form the model writes Python cells (`run_cell`) in which every
tactic is a function returning a handle; the cells run in the script sandbox
(`script_sandbox.ScriptHost`), and every tactic call is served by the same
`tactic_registry.invoke_agent` the tool form uses. These tests hold the
endpoint to that: one binding list for both backends, a prompt pinned per
form (`unittests_prewarm`), a reply built from the kernel's records, and the
run's meaning unchanged - prewarm, route delivery, the stop-reason nudge,
`chain_goal`, the finalizer, the last-step fallback, figure buffering and the
cancellation outcomes.

Offline throughout: the model is scripted. Everything that starts a sandbox
skips, with the reason, where Deno or the cached Pyodide package is missing.
"""
import _thread
import contextlib
import json
import os
import threading
import time
import unittest
from unittest import mock

# Figure sandboxes decide whether `plot`/`tikz` exist, and so the tool list
# and the prompt; the tests below must not depend on what is installed.
os.environ['TOYMATH_SANDBOX'] = 'off'

from unittests_do import (FakePlotBackend, FakeTikzBackend,  # noqa: E402
                          PREMATURE_REASON, ROUTED_INSTRUCTION,
                          ScriptedModel, exported_spans,
                          exporting_langfuse, message, tool_call)
import agent_do                                                # noqa: E402
import script_form                                             # noqa: E402
import script_sandbox                                          # noqa: E402
import strategy_routes                                         # noqa: E402
import tactic_registry                                         # noqa: E402
import tactic_skills                                           # noqa: E402
from agent_backends import base as agent_base                  # noqa: E402
from agent_backends import codex as codex_backend              # noqa: E402
from agent_backends import codex_transport                     # noqa: E402
from agent_backends import openrouter as openrouter_backend    # noqa: E402
from agent_do import DoSession, make_api, run_instruction      # noqa: E402
from ledger import Ledger                                      # noqa: E402

UNAVAILABLE = script_sandbox.unavailable_reason()
needs_sandbox = unittest.skipIf(
    UNAVAILABLE is not None, f'script sandbox unavailable: {UNAVAILABLE}')

SCRIPT = agent_do.SCRIPT_FORM
TOOLS = agent_do.TOOL_FORM


def cell(code, cid):
    return tool_call('run_cell', {'code': code}, cid)


class RecordingModel(ScriptedModel):
    """A scripted model that keeps what each turn was handed."""

    def __init__(self, turns):
        super().__init__(turns)
        self.inputs = []
        self.instructions = []

    async def get_response(self, system_instructions, input, *args,
                           **kwargs):
        self.instructions.append(system_instructions)
        self.inputs.append(input)
        return await super().get_response(system_instructions, input,
                                          *args, **kwargs)

    def outputs(self):
        """Every tool reply the model read, in order."""
        seen = []
        last = self.inputs[-1] if self.inputs else []
        for item in last if isinstance(last, list) else ():
            kind = (item.get('type') if isinstance(item, dict)
                    else getattr(item, 'type', None))
            if kind == 'function_call_output':
                seen.append(item.get('output') if isinstance(item, dict)
                            else getattr(item, 'output', None))
        return seen


@contextlib.contextmanager
def captured_runners():
    """Every CellRunner a run makes, so a test can look at its host after
    the run returned."""
    runners = []
    original = script_form.CellRunner.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        runners.append(self)
    with mock.patch.object(script_form.CellRunner, '__init__', init):
        yield runners


def _group_alive(pid):
    if pid is None:
        return False
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


# ---------------------------------------------------------------------------
# the surface: one binding list per form, converted by both backends
# ---------------------------------------------------------------------------

class TestScriptBindings(unittest.TestCase):
    def _bindings(self, form, **kwargs):
        return agent_do.make_tool_bindings(DoSession(**kwargs), form=form)

    def test_the_script_form_offers_run_cell_and_set_open_only(self):
        names = [b.name for b in self._bindings(SCRIPT)]
        self.assertEqual(names, list(script_form.SCRIPT_TOOL_NAMES))
        self.assertEqual(names, ['run_cell', 'set_open'])
        self.assertFalse(set(names) & set(tactic_registry.BY_NAME))

    def test_the_tool_form_is_untouched(self):
        for bindings in (agent_do.make_tool_bindings(DoSession()),
                         self._bindings(TOOLS), self._bindings(None)):
            self.assertEqual([b.name for b in bindings],
                             list(agent_do.TOOL_NAMES))

    def test_figure_tools_follow_their_backends_in_both_forms(self):
        for form, head in ((SCRIPT, ['run_cell', 'set_open']),
                           (TOOLS, list(agent_do.TOOL_NAMES))):
            both = self._bindings(form, plot_backend=FakePlotBackend(),
                                  tikz_backend=FakeTikzBackend())
            self.assertEqual([b.name for b in both], head + ['plot', 'tikz'])
            only = self._bindings(form, tikz_backend=FakeTikzBackend())
            self.assertEqual([b.name for b in only], head + ['tikz'])

    def test_shared_tools_are_the_same_binding_in_both_forms(self):
        kwargs = dict(plot_backend=FakePlotBackend(),
                      tikz_backend=FakeTikzBackend())
        tools = {b.name: b for b in self._bindings(TOOLS, **kwargs)}
        script = {b.name: b for b in self._bindings(SCRIPT, **kwargs)}
        for name in ('set_open', 'plot', 'tikz'):
            self.assertEqual(script[name].description,
                             tools[name].description, name)
            self.assertEqual(script[name].input_schema,
                             tools[name].input_schema, name)

    def test_run_cell_matches_the_agents_sdk_derivation(self):
        from agents import function_tool
        session = DoSession()
        runner = script_form.CellRunner(session)
        binding = agent_do._binding(runner.binding_function())
        derived = function_tool(runner.binding_function())
        self.assertEqual(binding.name, 'run_cell')
        self.assertEqual(binding.description, derived.description)
        self.assertEqual(binding.input_schema, derived.params_json_schema)
        self.assertEqual(list(binding.input_schema['properties']), ['code'])
        runner.close()

    def test_both_adapters_advertise_the_same_script_tools(self):
        dispatcher = agent_base.ToolDispatcher(
            self._bindings(SCRIPT, plot_backend=FakePlotBackend(),
                           tikz_backend=FakeTikzBackend()),
            agent_base.CancellationToken())
        sdk = openrouter_backend.function_tools(dispatcher)
        codex = codex_backend.dynamic_tools(dispatcher)
        self.assertEqual([tool.name for tool in sdk],
                         [tool['name'] for tool in codex])
        self.assertEqual([tool['name'] for tool in codex],
                         ['run_cell', 'set_open', 'plot', 'tikz'])
        for tool, record in zip(sdk, codex):
            self.assertEqual(tool.description, record['description'])
            self.assertEqual(tool.params_json_schema, record['inputSchema'])

    def test_the_codex_contract_expects_the_script_tools(self):
        dispatcher = agent_base.ToolDispatcher(self._bindings(SCRIPT))
        self.assertEqual(codex_backend.expected_model_tools(dispatcher), (
            'run_cell', 'set_open', 'message_user.request_user_input'))
        policy = codex_backend.role_policy(dispatcher.names)
        self.assertIn('run_cell, set_open', policy)
        self.assertNotIn('run_tactic', policy)

    def test_a_tactic_called_as_a_tool_is_sent_into_a_cell(self):
        class Args:
            kind = 'tool_not_found'
            tool_name = 'integrate_table'
            default_message = ''
        script = agent_base.ToolDispatcher(self._bindings(SCRIPT))
        text = openrouter_backend.tool_error_message(script, Args)
        self.assertIn('inside a run_cell cell', text)
        self.assertIn("skill('integration')", text)
        self.assertNotIn('run_tactic', text)
        tools = agent_base.ToolDispatcher(self._bindings(TOOLS))
        self.assertIn('run_tactic',
                      openrouter_backend.tool_error_message(tools, Args))


# ---------------------------------------------------------------------------
# the prompt
# ---------------------------------------------------------------------------

class TestScriptPrompt(unittest.TestCase):
    def test_the_function_reference_is_the_registry(self):
        reference = script_form.function_reference()
        for spec in tactic_registry.TACTICS:
            self.assertIn(f'\n{spec.name}(', '\n' + reference, spec.name)
            self.assertIn(spec.summary, reference, spec.name)
        self.assertIn('points_assemble(expr, var, roots_step:STEP, '
                      '*value_steps:STEP)', reference)
        self.assertEqual(
            sum(1 for line in reference.splitlines()
                if not line.startswith('# ')), len(tactic_registry.TACTICS))

    def test_the_problem_line_says_what_problem_is(self):
        given = script_form.build_prompt(goal=r'\int x \, dx')
        bare = script_form.build_prompt()
        self.assertIn('`problem` is a handle to the expression this task '
                      'states', given)
        self.assertNotIn('problem` is None', given)
        self.assertIn('so `problem` is None', bare)
        self.assertIn('never pass `problem` to a\n  function', bare)
        self.assertIn('states:\n      \\int x \\, dx\n  Start from it', given)
        # the two differ in that one line and nowhere else
        self.assertEqual(
            given.replace(script_form._problem_line(r'\int x \, dx'), ''),
            bare.replace(script_form._PROBLEM_NONE, ''))

    def test_the_problem_line_names_the_parts_of_a_system(self):
        system = script_form._problem_line('x+y=3, x-y=1')
        self.assertIn('x+y=3, x-y=1', system)
        self.assertIn('a system of 2 rows: `problem.rows()`', system)
        conjunction = script_form._problem_line(r'x+y=3 \land x-y=1 \land '
                                                'z=2')
        self.assertIn('a system of 3 rows', conjunction)
        relation = script_form._problem_line('x^2-1=0')
        self.assertIn('`problem.lhs` and `problem.rhs`', relation)
        self.assertNotIn('rows()', relation)
        plain = script_form._problem_line(r'\int x \, dx')
        self.assertNotIn('rows()', plain)
        self.assertNotIn('lhs', plain)

    def test_a_long_goal_is_cut_and_says_so(self):
        goal = '+'.join(f'x_{{{i}}}' for i in range(400))
        line = script_form._problem_line(goal)
        self.assertIn(goal[:script_form.PROBLEM_SHOWN] + ' ...', line)
        self.assertNotIn(goal, line)

    def test_routes_and_preload_reach_both_forms_byte_for_byte(self):
        routes = strategy_routes.match(ROUTED_INSTRUCTION)
        self.assertTrue(routes)
        preload = tactic_skills.render('limits', surface='script')
        kwargs = dict(routes=routes, preload=preload, preloaded=('limits',))
        tool_prompt = agent_do.build_prompt(**kwargs)
        script_prompt = script_form.build_prompt(**kwargs)
        suffix = ('\n' + strategy_routes.render(routes, loaded=('limits',))
                  + '\n' + preload)
        self.assertTrue(tool_prompt.endswith(suffix))
        self.assertTrue(script_prompt.endswith(suffix))
        self.assertEqual(script_form.build_prompt(),
                         script_prompt[:-len(suffix)])

    def test_figure_rules_ride_with_their_tools(self):
        plain = script_form.build_prompt()
        self.assertNotIn('## Plotting', plain)
        self.assertNotIn('## TikZ', plain)
        both = script_form.build_prompt(plotting=True, tikz=True)
        self.assertIn(agent_do._PLOT_RULES, both)
        self.assertIn(agent_do._TIKZ_RULES, both)
        self.assertIn('not in your cells', both)

    def test_the_tool_form_prompt_carries_no_script_rule(self):
        self.assertNotIn('run_cell', agent_do.build_prompt())
        self.assertNotIn('run_tactic(', script_form.build_prompt())


# ---------------------------------------------------------------------------
# the reply, from a host reply (no sandbox needed)
# ---------------------------------------------------------------------------

def _host_reply(**fields):
    reply = {'ok': True, 'status': 'completed', 'cell': 1, 'steps': [],
             'refusals': [], 'calls': 0, 'answer': None, 'printed': '',
             'error': None, 'variables': {}, 'stats': {}}
    reply.update(fields)
    return reply


def _var(ref, latex):
    return {'ref': ref, 'latex': latex}


#: Every measured rule of the core skill and of the tool form's do! mode,
#: by a phrase that identifies it, as the script prompt must carry it. A
#: trim that drops one fails here by name.
SCRIPT_PROMPT_RULES = (
    # the core skill's Core workflow
    ('one visible move at a time', 'Use `apply` plus `expand` to solve '
     'equations one visible move at a time'),
    ('collect before dividing', 'Use `collect` before dividing by a symbolic '
     'coefficient'),
    ('inequality sign cases', 'state the case as `assuming`'),
    ('each case its own step', 'record the opposite case as its own step'),
    ('union of the cases', 'assemble their union with cases_assemble'),
    ('equal under assuming', '`equal` takes `assuming` too'),
    ('check candidates', 'Use `substitute` plus `evaluate` to check '
     'candidate solutions'),
    ('rewrite needs a lemma', 'Use `rewrite` only with a registered lemma'),
    ('rewrite at', 'pass `at`'),
    ('named factoring', 'Use the two named factoring tactics'),
    ('several statements', 'when the answer is several statements at once'),
    ('equal is a query', 'Use `equal` for a query; `unknown` is not '
     'verification'),
    ('no solve or simplify', 'There is deliberately no `solve`, `simplify`, '
     'or general `factor` tactic'),
    # Decisions
    ('decide', '`decide` opens a decision'),
    # Trust rules
    ('continue from agree', 'Continue only from `agree` or `exact`'),
    ('refusal needs a new strategy', 'a refusal or `disagree` needs a new '
     'strategy'),
    ('domain-differs', '`domain-differs` needs an explicit domain '
     'qualification'),
    ('surface assumptions', 'Surface every recorded assumption'),
    ('assumptions not established', 'never claim they were established'),
    ('never proved', 'Results are mechanically checked, never proved'),
    ('notes unverified', 'Narrative comments and plots are unverified'),
    # the do! mode rules, in the script dialect
    ('load only what is needed', 'Load only the subject skills this '
     'derivation needs'),
    ('answer once', 'call `answer` once with an established value'),
    ('then stop', 'stop calling tools and reply in one short sentence'),
    ('no restating', 'Never restate ledger steps'),
    ('no tables or image links', 'draw markdown tables, or write image '
     'links'),
    ('change strategy', 'If a function refuses or its check disagrees, '
     'change strategy'),
    ('never unverified', 'Never present an unverified result as the answer'),
    ('confirm candidates', 'Confirm equation candidates with `substitute` '
     'plus `evaluate` when cheap'),
    ('no scratch work', 'do not put scratch work in notes'),
    ('abandoned path', 'note(text, from_step=h)'),
    ('from_step only when resuming', 'Pass `from_step` only when the very '
     'next move resumes there'),
    ('set_open once', 'call the `set_open` tool once'),
    ('the missing move', 'the exact missing move and what you tried'),
    ('formulas in dollars', 'formulas in $...$'),
    ('open certifies nothing', 'THIS session certified nothing'),
    ('no dressing up', 'Never dress the last step up as the answer'),
)


def _flat(text):
    return ' '.join(text.split())


class TestScriptPromptRules(unittest.TestCase):
    """R1: a script run carries every measured core and do!-mode rule."""

    def test_every_measured_rule_reaches_the_script_prompt(self):
        for goal in (None, r'\int x \, dx', 'x+y=3, x-y=1'):
            prompt = _flat(script_form.build_prompt(goal=goal))
            for rule, phrase in SCRIPT_PROMPT_RULES:
                self.assertIn(_flat(phrase), prompt, rule)

    def test_what_has_no_meaning_in_a_script_run_is_left_out(self):
        prompt = script_form.build_prompt()
        for absent in ('CLI', '--goal', '`claim`', '`conclude`',
                       'Call `run_tactic`', 'Call `load_skill`',
                       'call set_result'):
            self.assertNotIn(absent, prompt)

    def test_the_core_rules_are_the_skills_own_text(self):
        """One source: the sections come from the same SKILL.md the tool
        form renders, so the two forms cannot drift apart."""
        core = tactic_skills.render('core')
        rules = script_form.core_rules()
        self.assertIn(rules, script_form.build_prompt())
        for title in script_form.CORE_SECTIONS:
            self.assertIn(f'## {title}\n', rules)
        for paragraph in rules.split('\n\n'):
            self.assertIn(paragraph, core)
        # and the tool form still carries the same paragraphs
        tool_prompt = agent_do.build_prompt()
        for paragraph in rules.split('\n\n'):
            self.assertIn(paragraph, tool_prompt)

    def test_a_renamed_section_fails_loudly(self):
        with self.assertRaises(ValueError):
            tactic_skills.section_markdown('core', ('No such section',))

    def test_the_do_rules_are_the_script_dialect_of_the_tool_forms(self):
        self.assertIn(script_form.SCRIPT_DO_RULES, script_form.build_prompt())
        self.assertNotIn('set_result', script_form.SCRIPT_DO_RULES)
        self.assertNotIn('comment', script_form.SCRIPT_DO_RULES)
        self.assertNotIn('claim', script_form.SCRIPT_DO_RULES)


class TestScriptPromptReference(unittest.TestCase):
    """R2: the always-on reference is core; subjects arrive with their
    skill, and the catalog says what each is for."""

    def test_only_core_functions_are_always_on(self):
        prompt = script_form.build_prompt()
        for spec in tactic_registry.TACTICS:
            line = f'{tactic_registry.usage(spec, "script")}  # '
            if spec.skill == 'core':
                self.assertIn(line + spec.summary, prompt)
            else:
                self.assertNotIn(line, prompt, spec.name)

    def test_the_catalog_names_every_subject_in_the_script_dialect(self):
        prompt = script_form.build_prompt()
        catalog = tactic_skills.catalog_markdown(surface='script')
        self.assertIn(catalog, prompt)
        self.assertIn('Call `skill("name")` in a cell', catalog)
        self.assertNotIn('load_skill', catalog)
        subjects = {spec.skill for spec in tactic_registry.TACTICS} - {'core'}
        for name in subjects:
            self.assertIn(f'- `{name}` — ', catalog)
        # the tool form's catalog is unchanged
        self.assertIn('Call `load_skill` with the exact backticked subject',
                      tactic_skills.catalog_markdown())

    def test_no_subject_function_becomes_unreachable(self):
        """Each subject skill's script rendering ends with every one of its
        functions - as a preloaded block and as a mid-run `skill()` reply."""
        import context_prewarm
        subjects = sorted({spec.skill for spec in tactic_registry.TACTICS}
                          - {'core'})
        for name in subjects:
            interface = tactic_skills.interface_markdown(name, 'script')
            rendered = tactic_skills.render(name, surface='script')
            self.assertTrue(rendered.endswith(interface), name)
            for spec in tactic_registry.tactics(name):
                self.assertIn(f'`{tactic_registry.usage(spec, "script")}`',
                              interface)
            reply, _ = script_form.render_reply(_host_reply(
                skills_loaded=[name]))
            self.assertTrue(reply.endswith(interface), name)
            markdown, loaded, dropped = context_prewarm.preload_markdown(
                (name,), budget=10 ** 6, surface='script')
            self.assertEqual(loaded, (name,))
            self.assertTrue(markdown.rstrip().endswith(interface), name)


class TestReply(unittest.TestCase):
    def test_only_new_or_changed_variables_are_listed(self):
        first, seen = script_form.render_reply(_host_reply(
            variables={'a': _var('@s1', 'x+1'), 'problem': _var('@goal', 'g')},
            stats={'startup_ms': 900}))
        self.assertIn('a = <@s1> x+1', first)
        self.assertNotIn('problem =', first)
        second, seen = script_form.render_reply(_host_reply(
            variables={'a': _var('@s1', 'x+1'), 'b': _var('@s2', 'x+2')}),
            seen)
        self.assertNotIn('a = <@s1>', second)
        self.assertIn('b = <@s2> x+2', second)
        third, seen = script_form.render_reply(_host_reply(
            variables={'a': _var('@s3', 'y'), 'b': _var('@s2', 'x+2'),
                       'parts': [_var('@s3.piece[0]', 'p0')]}), seen)
        self.assertIn('a = <@s3> y', third)
        self.assertIn('parts = [<@s3.piece[0]> p0]', third)
        self.assertNotIn('b = <@s2>', third)

    def test_a_fresh_process_lists_everything_again(self):
        _, seen = script_form.render_reply(_host_reply(
            variables={'a': _var('@s1', 'x+1')}))
        text, _ = script_form.render_reply(_host_reply(
            variables={'a': _var('@s1', 'x+1')},
            stats={'startup_ms': 950.0}), seen)
        self.assertIn('a = <@s1> x+1', text)
        _, after_kill = script_form.render_reply(_host_reply(
            status='killed', ok=False, error='stopped',
            variables={}), seen)
        self.assertEqual(after_kill, {})

    def test_a_loaded_skill_arrives_whole_in_the_reply(self):
        text, _ = script_form.render_reply(_host_reply(
            skills_loaded=['limits']))
        self.assertIn(tactic_skills.render('limits', surface='script'), text)
        self.assertIn("SKILL LOADED: 'limits'", text)
        self.assertNotIn('Call `run_tactic`', text)

    def test_truncated_printed_output_says_so(self):
        long = ''.join(f'line {n}\n' for n in range(1000))
        text, _ = script_form.render_reply(_host_reply(
            printed=long, printed_chars=len(long)))
        self.assertIn(f'TRUNCATED: the last {script_form.PRINTED_SHOWN} of '
                      f'{len(long)} characters', text)
        self.assertIn('line 999', text)
        self.assertNotIn('line 0\n', text)
        cut = '...' + 'y' * script_form.LIBRARY_PRINTED_CAP
        text, _ = script_form.render_reply(_host_reply(
            printed=cut[-8000:], printed_chars=len(cut)))
        self.assertIn('of more than 16000 characters', text)
        short, _ = script_form.render_reply(_host_reply(printed='hi\n'))
        self.assertIn('printed:\n  hi', short)
        self.assertNotIn('TRUNCATED', short)

    def test_the_library_cap_is_the_one_the_reply_assumes(self):
        with open(script_sandbox.LIBRARY_PATH, encoding='utf-8') as fh:
            source = fh.read()
        self.assertIn(f'_MAX_PRINTED = {script_form.LIBRARY_PRINTED_CAP}\n',
                      source)

    def test_host_paths_are_redacted_from_what_the_model_reads(self):
        checkout = os.path.dirname(os.path.dirname(
            os.path.abspath(script_form.__file__)))
        home = os.path.expanduser('~')
        redact = script_form._redactor()
        text, _ = script_form.render_reply(_host_reply(
            printed=f'{checkout}/engine/script_runner.mjs\n{home}/.cache\n',
            error=None), redact=redact)
        self.assertIn('<toymath>/engine/script_runner.mjs', text)
        self.assertIn('<home>/.cache', text)
        self.assertNotIn(home, text)
        # a redaction shortens the text; it must not read as a cut
        self.assertNotIn('TRUNCATED', text)

    def test_every_piece_from_the_cell_is_redacted(self):
        home = os.path.expanduser('~')
        long_path = home + '/' + 'a' * 300
        text, _ = script_form.render_reply(_host_reply(
            status='error', ok=False,
            error=f'FileNotFoundError: {long_path}',
            notes=[f'see {home}/x'],
            steps=[{'id': 's1', 'op': 'comment', 'text': f'{home}/notes'}],
            refusals=[{'request': 'call', 'tactic': 'expand',
                       'error': f'cannot parse {home}/y'}],
            variables={'h': {'ref': '@s1', 'latex': f'{home}/z'}}),
            redact=script_form._redactor())
        self.assertNotIn(home, text)
        for shown in ('<home>/x', '<home>/notes', '<home>/y', '<home>/z',
                      '<home>/aaa'):
            self.assertIn(shown, text)

    def test_a_refused_cell_says_what_survived(self):
        text, _ = script_form.render_reply(_host_reply(
            status='error', ok=False,
            steps=[{'id': 's4', 'op': 'expand', 'result': 'x', 'check':
                    'exact'}],
            refusals=[{'request': 'call', 'tactic': 'apply', 'error': 'a'},
                      {'request': 'call', 'tactic': 'diff', 'error': 'b'}],
            error='Refused: diff: b (cell line 3)'))
        self.assertIn('s4 expand -> x   [exact]', text)
        self.assertIn('Refused: diff: b (cell line 3)', text)
        self.assertIn('The cell stopped at that line. Steps and variables '
                      'from before it are kept.', text)
        self.assertIn('(1 refused call(s) were caught', text)
        self.assertIn('refused apply: a', text)

    def test_an_accepted_answer_closes_the_task(self):
        text, _ = script_form.render_reply(_host_reply(answer={
            'result': 'x', 'selection': 'r1',
            'provenance': {'status': 'verified', 'step': 's7'}}))
        self.assertIn('ANSWER ACCEPTED (s7)', text)
        self.assertIn('stop calling tools', text)

    def test_an_unstartable_sandbox_is_said_plainly(self):
        text, seen = script_form.render_reply(_host_reply(
            status='unavailable', ok=False,
            error='the sandbox could not start: deno not found'))
        self.assertIn('UNAVAILABLE: the sandbox could not start', text)
        self.assertIn('No cell can run', text)
        self.assertEqual(seen, {})


class TestRefusalDialect(unittest.TestCase):
    """The registry's refusals stay worded for the tool form (tests pin
    them); the host re-spells them in the script form's own terms."""

    def test_the_registry_strings_are_unchanged(self):
        tools = tactic_registry.invoke_agent(
            'integrate_table', ['x', 'x'], DoSession())
        self.assertIn("call load_skill('integration') first", tools['error'])

    def test_each_refusal_names_the_script_forms_call(self):
        session = DoSession()
        gated = tactic_registry.invoke_agent('limit_evaluate', ['x', '1'],
                                             session)
        missing = tactic_registry.invoke_agent(
            'limit_evaluate', ['x'], session, require_loaded=False)
        extra = tactic_registry.invoke_agent(
            'limit_evaluate', ['a', 'b', 'c', 'd'], session,
            require_loaded=False)
        self.assertEqual(
            script_sandbox.script_dialect(gated['error'], 'limit_evaluate'),
            "tactic 'limit_evaluate' belongs to unloaded skill 'limits'; "
            "call skill('limits') first")
        self.assertEqual(
            script_sandbox.script_dialect(missing['error'], 'limit_evaluate'),
            'missing argument value; call it as '
            'limit_evaluate(expr, value, assuming=None)')
        self.assertEqual(
            script_sandbox.script_dialect(extra['error'], 'limit_evaluate'),
            'too many arguments (expected limit_evaluate(expr, value, '
            'assuming=None)); call it as limit_evaluate(expr, value, '
            'assuming=None)')
        self.assertNotIn('limits', session.loaded_skills)

    def test_the_designation_refusal_names_answer(self):
        self.assertEqual(
            script_sandbox.script_dialect(
                'set_result designates a whole recorded result; @s1.rhs is a '
                'part of one'),
            'answer designates a whole recorded result; @s1.rhs is a part '
            'of one')

    def test_the_signature_is_the_reference_line(self):
        for spec in tactic_registry.TACTICS:
            signature = tactic_registry.usage(spec, 'script')
            self.assertTrue(signature.startswith(spec.name + '('))
            self.assertIn(f'{signature}  # {spec.summary}',
                          script_form.function_reference())


class TestSkillDialect(unittest.TestCase):
    """A rendered skill's generated interface is written in the dialect of
    the run that reads it; the SKILL.md prose is the same text in both."""

    def test_the_interface_section_is_written_as_functions(self):
        script = tactic_skills.render('limits', surface='script')
        tools = tactic_skills.render('limits')
        body = tools.split('## Tactic interface')[0]
        self.assertTrue(script.startswith(body))
        self.assertIn('## Function interface', script)
        self.assertNotIn('## Tactic interface', script)
        for spec in tactic_registry.tactics('limits'):
            self.assertIn(f'- `{tactic_registry.usage(spec, "script")}` — '
                          f'{spec.summary}.', script)
            self.assertNotIn(f'`{tactic_registry.usage(spec, "agent")}`',
                             script)

    def test_the_tool_form_rendering_is_unchanged(self):
        self.assertIn('Call `run_tactic` with the tactic name',
                      tactic_skills.render('limits'))

    def test_a_preloaded_skill_is_written_as_functions(self):
        import context_prewarm
        markdown, loaded, _ = context_prewarm.preload_markdown(
            ('limits',), surface='script')
        self.assertEqual(loaded, ('limits',))
        self.assertIn(tactic_skills.render('limits', surface='script')
                      .strip(), markdown)
        self.assertNotIn('Call `run_tactic`', markdown)


# ---------------------------------------------------------------------------
# refusals before anything is spent
# ---------------------------------------------------------------------------

class _Recorder(object):
    """A backend that must never be started."""

    def __init__(self):
        self.requests = []

    def start(self, request):          # pragma: no cover - the assertion
        self.requests.append(request)
        raise AssertionError('the backend was started')


class TestRefusedBeforeSpending(unittest.TestCase):
    def _run(self, instruction, **kwargs):
        recorder = _Recorder()
        with mock.patch.object(agent_do, 'resolve_backend',
                               lambda **kw: recorder):
            with self.assertRaises(agent_do.DoAgentError) as caught:
                run_instruction(instruction, prewarm=True, **kwargs)
        self.assertEqual(recorder.requests, [])
        return str(caught.exception)

    def test_an_unavailable_sandbox_refuses_the_run(self):
        with mock.patch.object(script_sandbox, 'unavailable_reason',
                               lambda deno=None: 'deno not found - install '
                               'it (brew install deno)'):
            error = self._run('expand (x+1)^2')
        self.assertIn('script sandbox', error)
        self.assertIn('deno not found', error)
        self.assertIn('brew install deno', error)
        self.assertIn('deno cache npm:pyodide@'
                      + script_sandbox.PYODIDE_VERSION, error)

    def test_an_unavailable_sandbox_never_falls_back_to_the_tool_form(self):
        """The refusal reaches the notebook as the cell's error; a proof
        cell, which needs no sandbox, still runs."""
        with mock.patch.object(script_sandbox, 'unavailable_reason',
                               lambda deno=None: 'deno not found'):
            for prewarm in (True, False):
                recorder = _Recorder()
                with mock.patch.object(agent_do, 'resolve_backend',
                                       lambda **kw: recorder):
                    with self.assertRaises(agent_do.DoAgentError):
                        run_instruction('expand (x+1)^2', prewarm=prewarm)
                self.assertEqual(recorder.requests, [])
            backend = _Answering()
            with mock.patch.object(agent_do, 'resolve_backend',
                                   lambda **kw: backend):
                run_instruction('prove x = x', proof_goal='x = x',
                                prewarm=False)
        self.assertEqual(backend.requests[-1].dispatcher.names,
                         agent_do.TOOL_NAMES)

    def test_a_proof_run_has_no_script_form(self):
        error = self._run('prove x = x', form=SCRIPT, proof_goal='x = x')
        self.assertIn('proof-mode', error)
        self.assertIn('tool form', error)

    def test_an_unknown_form_is_refused(self):
        error = self._run('expand (x+1)^2', form='scripted')
        self.assertIn('scripted', error)


# ---------------------------------------------------------------------------
# the default form: script unless the run is a proof
# ---------------------------------------------------------------------------

class _Answering(object):
    """A backend that records the executor's request and finishes at once,
    without running a cell."""

    def __init__(self):
        self.requests = []

    def start(self, request):
        self.requests.append(request)
        outcome = agent_base.AgentOutcome(status=agent_base.COMPLETED)

        class Done(object):
            def wait(self, timeout=None):
                return outcome

            def cancel(self, reason=None):
                return True

            def contain(self, reason=None):
                return True
        return Done()


class TestTheDefaultForm(unittest.TestCase):
    """No switch: every non-proof run is the script form, every proof-mode
    run the tool form, and only a test module can ask for anything else."""

    def _executor(self, instruction='expand (x+1)^2', **kwargs):
        backend = _Answering()
        with mock.patch.object(agent_do, 'resolve_backend',
                               lambda **kw: backend), \
                mock.patch.object(script_sandbox, 'unavailable_reason',
                                  lambda deno=None: None):
            res = run_instruction(instruction, prewarm=False, **kwargs)
        return backend.requests[-1], res

    def test_a_non_proof_run_is_the_script_form_by_default(self):
        request, res = self._executor(chain_goal='(x+1)^2')
        self.assertEqual(request.dispatcher.names, ('run_cell', 'set_open'))
        self.assertEqual(request.developer_instructions,
                         script_form.build_prompt(goal='(x+1)^2'))
        self.assertEqual(request.trace_metadata['form'], SCRIPT)
        self.assertEqual(res['form'], SCRIPT)
        self.assertEqual(res['script']['cells'], 0)

    def test_a_proof_run_shows_the_seven_tools_and_todays_prompt(self):
        request, res = self._executor('prove x = x', proof_goal='x = x')
        self.assertEqual(request.dispatcher.names, agent_do.TOOL_NAMES)
        self.assertEqual(len(request.dispatcher.names), 7)
        self.assertEqual(request.developer_instructions,
                         agent_do.build_prompt(prove_mode=True))
        self.assertNotIn('form', request.trace_metadata)
        self.assertNotIn('form', res)
        self.assertNotIn('script', res)

    def test_no_environment_variable_selects_the_form(self):
        self.assertFalse(hasattr(agent_do, 'FORM_VAR'))
        self.assertFalse(hasattr(agent_do, 'selected_form'))
        for value in ('tools', 'tool', 'off'):
            with mock.patch.dict(os.environ, {'TOYMATH_AGENT_FORM': value}):
                request, _ = self._executor()
            self.assertEqual(request.dispatcher.names,
                             ('run_cell', 'set_open'))

    def test_the_figure_switch_does_not_touch_the_script_form(self):
        """TOYMATH_SANDBOX keeps meaning the figure sandboxes only."""
        for value in ('off', 'auto'):
            with mock.patch.dict(os.environ, {'TOYMATH_SANDBOX': value}):
                request, _ = self._executor()
            self.assertEqual(request.dispatcher.names[:2],
                             ('run_cell', 'set_open'))

    def test_the_test_side_setting_gives_todays_tool_form(self):
        """What the unported tool-form tests use: one module attribute, not
        an argument or a variable a notebook can reach. Under it a non-proof
        run is exactly the tool form it was before the script form."""
        from unittests_do import tool_form_for_module
        patcher = tool_form_for_module()
        patcher.start()
        try:
            request, res = self._executor()
        finally:
            patcher.stop()
        self.assertEqual(request.dispatcher.names, agent_do.TOOL_NAMES)
        self.assertEqual(request.developer_instructions,
                         agent_do.build_prompt(
                             routes=strategy_routes.match('expand (x+1)^2')))
        self.assertNotIn('form', res)
        self.assertEqual(agent_do._NON_PROOF_FORM, SCRIPT)

    def test_an_explicit_form_is_internal_and_honoured(self):
        request, _ = self._executor(form=TOOLS)
        self.assertEqual(request.dispatcher.names, agent_do.TOOL_NAMES)
        request, _ = self._executor(form=SCRIPT)
        self.assertEqual(request.dispatcher.names, ('run_cell', 'set_open'))


# ---------------------------------------------------------------------------
# end to end, through the real sandbox, with a scripted model
# ---------------------------------------------------------------------------

def _run(instruction, turns, **kwargs):
    model = RecordingModel([list(turn) for turn in turns])
    kwargs.setdefault('prewarm', False)
    with captured_runners() as runners:
        res = run_instruction(instruction, model=model, **kwargs)
    return res, model, runners


class _ThreadedBackend(object):
    """A backend whose worker body is `body(request, handle)`."""

    def __init__(self, body):
        self.body = body

    def start(self, request):
        body = self.body

        class Handle(agent_base.ThreadedRunHandle):
            def __init__(self, request):
                super().__init__(request)
                self.stopped = threading.Event()

            def run(self):
                return body(self.request, self)

            def request_cancel(self, reason):
                self.stopped.set()
        self.handle = Handle(request)
        return self.handle.start()


@needs_sandbox
class TestScriptRuns(unittest.TestCase):
    """A script-form run means what a tool-form run means."""

    def assertSandboxGone(self, runners):
        self.assertEqual(len(runners), 1)
        host = runners[0].host
        self.assertIsNone(host.pid)
        return host

    def test_a_derivation_closes_through_run_cell(self):
        # by parts, its remaining integral by the table, the close citing
        # both steps by handle, and the answer by handle: one cell
        ledger = Ledger()
        res, model, runners = _run(
            r'int! \int x e^{x} \, dx', [
                [cell('skill("integration")\n'
                      'bp = integrate_by_parts(problem, "x", "x", "e^{x}")\n'
                      'rest = bp.terms()[1]\n'
                      'print(rest)\n'
                      'F = integrate_table(r"\\int e^{x} \\, d x", "x")\n'
                      'done = integrate_by_parts_close(bp, F)\n'
                      'answer(done)', 'c1')],
                [message('Closed.')],
            ], ledger=ledger, chain_goal=r'\int x e^{x} \, dx')
        self.assertTrue(res['ok'], res.get('error'))
        self.assertEqual(res['form'], SCRIPT)
        self.assertEqual(
            [s['op'] for s in res['steps']] or model.outputs(),
            ['integrate_by_parts', 'integrate_table',
             'integrate_by_parts_close'])
        self.assertEqual(res['final_provenance']['status'], 'verified')
        self.assertEqual(res['final_provenance']['method'], 'reference')
        self.assertEqual(res['final_provenance']['step'],
                         res['steps'][-1]['id'])
        self.assertEqual(res['script']['cells'], 1)
        self.assertEqual(ledger.replay()['status'], 'verified')
        self.assertSandboxGone(runners)

    def test_an_answer_by_handle_is_the_designated_result(self):
        ledger = Ledger()
        streamed = []
        res, model, runners = _run(
            'expand (x+1)^2', [
                [cell('h = expand(problem)\nanswer(h)', 'c1')],
                [message('Expanded.')],
            ], ledger=ledger, chain_goal='(x+1)^2', on_step=streamed.append)
        self.assertTrue(res['ok'], res.get('error'))
        self.assertEqual(res['final_result'], 'x^{2}+2x+1')
        self.assertEqual(res['final_provenance']['method'], 'reference')
        self.assertEqual(res['final_provenance']['status'], 'verified')
        self.assertEqual([s['op'] for s in res['steps']], ['expand'])
        self.assertEqual(res['steps'][0]['input_ref'],
                         {'goal': '(x+1)^2', 'path': []})
        # streamed to the notebook by the ordinary record path
        self.assertEqual([s['id'] for s in streamed], ['s1'])
        reply = model.outputs()[0]
        self.assertIn('s1 expand -> x^{2}+2x+1', reply)
        self.assertIn('ANSWER ACCEPTED (s1)', reply)
        self.assertEqual(res['summary'], 'Expanded.')
        self.assertEqual(ledger.replay()['status'], 'verified')
        self.assertSandboxGone(runners)

    def test_a_refused_cell_keeps_its_steps_and_the_run_recovers(self):
        ledger = Ledger()
        res, model, runners = _run(
            'expand (x+1)^2', [
                [cell('h = expand(problem)\n'
                      'bad = rewrite_as(h, "x^2+2x+2")\n'
                      'print("never")', 'c1')],
                [cell('answer(h)', 'c2')],
                [message('done')],
            ], ledger=ledger, chain_goal='(x+1)^2')
        self.assertEqual(res['final_result'], 'x^{2}+2x+1')
        first, second = model.outputs()
        self.assertIn('s1 expand', first)
        self.assertIn('Refused: rewrite_as', first)
        self.assertIn('The cell stopped at that line', first)
        self.assertIn('h = <@s1>', first)
        self.assertNotIn('never', first)
        # the variable survived the refusal and is not listed again
        self.assertNotIn('h = <@s1>', second)
        self.assertIn('ANSWER ACCEPTED', second)
        log = res['script']['cell_log']
        self.assertEqual([c['status'] for c in log], ['error', 'completed'])
        self.assertEqual(log[0]['steps'], ['s1'])
        self.assertEqual(ledger.replay()['status'], 'verified')

    def test_a_skill_loaded_in_a_cell_reaches_the_model_whole(self):
        res, model, _ = _run(
            'integrate x^2', [
                [cell('try:\n'
                      '    integrate_power_rule(problem, "x")\n'
                      'except Refused as exc:\n'
                      '    print(exc.error)\n'
                      'skill("integration")       # return value discarded\n'
                      'F = integrate_power_rule(problem, "x")', 'c1')],
                [cell('skill("integration")', 'c2')],
                [message('done')],
            ], chain_goal=r'\int x^2 \, dx')
        first, second = model.outputs()
        self.assertIn("call skill('integration') first", first)
        self.assertNotIn('load_skill(', first)
        self.assertIn(tactic_skills.render('integration', surface='script'),
                      first)
        self.assertIn('integrate_power_rule ->', first)
        # loaded once: the second call adds no second copy
        self.assertNotIn("SKILL LOADED", second)
        self.assertEqual(res['script']['cell_log'][0]['skills_loaded'],
                         ['integration'])

    def test_a_bare_cell_is_told_problem_is_none(self):
        res, model, _ = _run(
            r'expand (x+1)^2', [
                [cell('print(problem)\nh = expand("(x+1)^2")', 'c1')],
                [message('done')],
            ])
        self.assertIn('so `problem` is None', model.instructions[0])
        self.assertIn('printed:\n  None', model.outputs()[0])
        # no goal: the last-step fallback stands, as in the tool form
        self.assertEqual(res['final_result'], 'x^{2}+2x+1')
        self.assertEqual(res['final_provenance']['method'], 'last-step')

    def test_the_last_step_fallback_still_closes_only_the_goal(self):
        res, _, _ = _run(
            'expand (x+1)^2', [
                [cell('h = expand(problem)\nexpand("(y+2)^2")', 'c1')],
                [message('done')],
            ], chain_goal='(x+1)^2')
        self.assertIsNone(res['final_result'])
        self.assertEqual(res['final_provenance']['method'],
                         'last-step-disconnected')

    def test_a_premature_open_is_nudged_and_still_ends_open(self):
        res, model, _ = _run(
            ROUTED_INSTRUCTION, [
                [cell('h = rewrite_as("(x+1)^2", "x^2+2x+1")', 'c1')],
                [tool_call('set_open', {'reason': PREMATURE_REASON}, 'c2')],
                [message('Left open.')],
            ])
        self.assertTrue(res['strategy_routes'])
        self.assertTrue(res['stop_nudge']['fired'], res['stop_nudge'])
        self.assertEqual(res['stop_nudge']['stage'], 'isolate-assignments')
        self.assertIsNone(res['final_result'])
        self.assertEqual(res['final_provenance']['status'], 'open')
        nudge = json.loads(model.outputs()[1])
        self.assertIn('nudge', nudge)
        # the route was delivered in the script prompt, as in the tool form
        self.assertIn(strategy_routes.render(
            strategy_routes.match(ROUTED_INSTRUCTION)),
            model.instructions[0])

    def test_a_caught_refusal_then_a_step_is_not_in_the_way(self):
        res, _, _ = _run(
            ROUTED_INSTRUCTION, [
                [cell('try:\n'
                      '    rewrite_as("(x+1)^2", "x^2+2x+2")\n'
                      'except Refused:\n'
                      '    h = rewrite_as("(x+1)^2", "x^2+2x+1")', 'c1')],
                [tool_call('set_open', {'reason': PREMATURE_REASON}, 'c2')],
                [message('Left open.')],
            ])
        self.assertTrue(res['stop_nudge']['fired'], res['stop_nudge'])

    def test_an_uncaught_refusal_before_the_stop_suppresses_the_nudge(self):
        res, _, _ = _run(
            ROUTED_INSTRUCTION, [
                [cell('h = rewrite_as("(x+1)^2", "x^2+2x+1")\n'
                      'rewrite_as(h, "x^2+2x+2")', 'c1')],
                [tool_call('set_open', {'reason': PREMATURE_REASON}, 'c2')],
                [message('Left open.')],
            ])
        self.assertFalse(res['stop_nudge']['fired'])
        self.assertEqual(res['stop_nudge']['suppressed'],
                         'refusal-in-the-way')

    def test_stop_mid_cell_interrupts_cleanly_and_leaves_no_process(self):
        ledger = Ledger()
        replies = []

        def stop_soon(step):
            threading.Timer(0.3, _thread.interrupt_main).start()

        def body(request, handle):
            replies.append(request.dispatcher.dispatch('run_cell', {
                'code': 'h = expand("(x+1)^2")\nwhile True:\n    pass'}))
            handle.stopped.wait(5)
            return agent_base.AgentOutcome(final_text='never shown')

        backend = _ThreadedBackend(body)
        started = time.monotonic()
        with captured_runners() as runners, \
                mock.patch.object(agent_do, 'resolve_backend',
                                  lambda **kw: backend):
            res = run_instruction('expand it', ledger=ledger,
                                  prewarm=False, on_step=stop_soon,
                                  grace_period=2.0)
        self.assertLess(time.monotonic() - started, 8)   # not the idle kill
        self.assertEqual(res['status'], 'interrupted')
        self.assertTrue(res['cancelled'])
        self.assertIsNone(res['final_result'])
        self.assertEqual([s['op'] for s in res['steps']], ['expand'])
        self.assertEqual(res['partial_result'], 'x^{2}+2x+1')
        host = runners[0].host
        self.assertTrue(host.stopped)
        self.assertIsNone(host.pid)
        self.assertEqual(ledger.replay()['status'], 'verified')
        # the dispatcher answers a stopped run, whatever the cell said
        self.assertIn('stopped', replies[0])
        self.assertEqual(json.loads(replies[0])['cancelled'], True)

    def test_budget_exhaustion_ends_the_run_and_the_sandbox(self):
        res, _, runners = _run(
            'expand (x+1)^2', [
                [cell('h = expand(problem)', 'c1')],
                [cell('print(h)', 'c2')],
                [message('never')],
            ], chain_goal='(x+1)^2',
            budget=agent_base.AgentBudget(max_tool_calls=1))
        self.assertEqual(res['status'], 'budget_exhausted')
        self.assertIsNone(res['final_result'])
        self.assertEqual(res['script']['cells'], 1)
        host = runners[0].host
        self.assertIsNone(host.pid)

    def test_a_failed_run_still_ends_its_sandbox(self):
        pids = []

        def body(request, handle):
            request.dispatcher.dispatch('run_cell', {'code': 'x = 1'})
            pids.append(runners[0].host.pid)
            raise RuntimeError('provider fell over')

        backend = _ThreadedBackend(body)
        with captured_runners() as runners, \
                mock.patch.object(agent_do, 'resolve_backend',
                                  lambda **kw: backend):
            res = run_instruction('anything', prewarm=False)
        self.assertEqual(res['status'], 'failed')
        self.assertIn('provider fell over', res['error'])
        self.assertIsNotNone(pids[0])
        self.assertIsNone(runners[0].host.pid)
        deadline = time.monotonic() + 5
        while _group_alive(pids[0]) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(_group_alive(pids[0]))

    def test_a_backend_that_refuses_to_start_leaves_nothing(self):
        class Refusing(object):
            def start(self, request):
                raise agent_do.DoAgentError('log in first')

        with captured_runners() as runners, \
                mock.patch.object(agent_do, 'resolve_backend',
                                  lambda **kw: Refusing()):
            with self.assertRaises(agent_do.DoAgentError):
                run_instruction('anything', prewarm=False)
        self.assertIsNone(runners[0].host.pid)
        self.assertEqual(runners[0].host.cells, 0)

    def test_prewarm_preloads_skills_the_cells_can_use(self):
        res, model, _ = _run(
            'integrate x^2', [
                [message('skills: integration\nroute: none')],
                [cell('F = integrate_power_rule(problem, "x")', 'c1')],
                [message('done')],
            ], chain_goal=r'\int x^2 \, dx', prewarm=True)
        self.assertEqual(res['context_prewarm']['skills'], ['integration'])
        executor_prompt = model.instructions[-1]
        self.assertIn(tactic_skills.render('integration', surface='script'),
                      executor_prompt)
        self.assertNotIn('Call `run_tactic`', executor_prompt)
        self.assertIn('integrate_power_rule ->', model.outputs()[0])
        self.assertNotIn('SKILL LOADED', model.outputs()[0])

    def test_figures_are_buffered_as_in_the_tool_form(self):
        res, model, _ = _run(
            'expand (x+1)^2 and plot it', [
                [cell('h = expand(problem)', 'c1')],
                [tool_call('plot', {'code': 'plt.plot([1, 2])',
                                    'caption': 'a line'}, 'c2')],
                [message('done')],
            ], chain_goal='(x+1)^2', plot_backend=FakePlotBackend())
        self.assertTrue(res['ok'], res.get('error'))
        self.assertEqual([f['caption'] for f in res['figures']], ['a line'])
        self.assertIn('## Plotting', model.instructions[0])

    def test_a_refusal_in_a_cell_names_the_function_signature(self):
        res, model, _ = _run(r'evaluate \lim_{x \to 2} x^2', [
            [cell('skill("limits")\n'
                  'try:\n'
                  '    limit_evaluate(problem, None)\n'
                  'except Exception as exc:\n'
                  '    print("caught", exc)\n'
                  'limit_evaluate(problem)', 'c1')],
            [message('done')],
        ], chain_goal=r'\lim_{x \to 2} x^2')
        reply = model.outputs()[0]
        signature = 'limit_evaluate(expr, value, assuming=None)'
        self.assertIn(f'caught limit_evaluate: missing argument value; call '
                      f'it as {signature}', reply)
        self.assertIn(f'Refused: limit_evaluate: missing argument value; '
                      f'call it as {signature}', reply)
        self.assertIn('(1 refused call(s) were caught', reply)
        self.assertNotIn('usage:', reply)
        self.assertNotIn('EXPR VALUE', reply)

    def test_a_long_print_is_cut_from_the_front_and_says_so(self):
        """The reply shows the tail of what a cell printed and says how much
        it cut, with both numbers; past the library's own cap the true
        length is unknown and the reply says that instead."""
        res, model, _ = _run('print a lot', [
            [cell('print("FIRST")\n'
                  'for i in range(50):\n'
                  '    print(str(i).rjust(99, "."))\n'
                  'print("LAST")', 'c1')],
            [cell('print("y" * 20000)', 'c2')],
            [message('done')],
        ])
        first, second = model.outputs()
        printed = 6 + 50 * 100 + 5           # FIRST\n, the lines, LAST\n
        shown = script_form.PRINTED_SHOWN
        self.assertIn(f'printed (TRUNCATED: the last {shown} of {printed} '
                      'characters):', first)
        self.assertIn('LAST', first)
        self.assertNotIn('FIRST', first)
        self.assertIn(f'of more than {script_form.LIBRARY_PRINTED_CAP} '
                      'characters', second)

    def test_a_cell_cannot_read_host_paths_into_the_reply(self):
        """Emscripten's `_` is cleared in the runner; `Deno.mainModule` and
        `Deno.execPath()` stay readable (the grant list is the boundary,
        not hiding them), so the kernel redacts them in the reply."""
        home = os.path.expanduser('~')
        res, model, _ = _run('look around', [
            [cell('import os, js\n'
                  'print("underscore", os.environ.get("_"))\n'
                  'print("main", js.Deno.mainModule)\n'
                  'print("exec", js.Deno.execPath())\n'
                  'raise RuntimeError(str(js.Deno.mainModule))', 'c1')],
            [message('done')],
        ])
        reply = model.outputs()[0]
        self.assertIn('underscore None', reply)
        self.assertIn('main file://<toymath>/engine/script_runner.mjs',
                      reply)
        self.assertIn('RuntimeError: file://<toymath>/engine/', reply)
        self.assertNotIn(home, reply)
        self.assertEqual(res['script']['cell_log'][0]['status'], 'error')

    def test_the_codex_backend_runs_a_script_cell(self):
        transport = codex_transport.TranscriptTransport([
            {'tool': 'run_cell',
             'arguments': {'code': 'h = expand(problem)\nanswer(h)'}},
            {'message': 'done'}])
        ledger = Ledger()
        with captured_runners() as runners:
            res = run_instruction(
                'expand (x+1)^2', ledger=ledger, chain_goal='(x+1)^2',
                prewarm=False,
                backend=codex_backend.CodexBackend(transport=transport))
        self.assertTrue(res['ok'], res.get('error'))
        self.assertEqual(res['final_result'], 'x^{2}+2x+1')
        thread = transport.requests[0]
        self.assertEqual([t['name'] for t in thread.dynamic_tools],
                         ['run_cell', 'set_open'])
        self.assertIn('run_cell, set_open', thread.developer_instructions)
        self.assertIn('# ToyMath, script form', thread.developer_instructions)
        self.assertIsNone(runners[0].host.pid)
        self.assertEqual(ledger.replay()['status'], 'verified')


class _OneCell(object):
    """A backend that runs one cell per request through the run's own
    dispatcher, then completes."""

    def __init__(self, code):
        self.code = code
        self.replies = []
        self.names = []

    def start(self, request):
        self.names.append(request.dispatcher.names)
        self.replies.append(request.dispatcher.dispatch(
            'run_cell', {'code': self.code}))
        outcome = agent_base.AgentOutcome(status=agent_base.COMPLETED)

        class Done(object):
            def wait(self, timeout=None):
                return outcome

            def cancel(self, reason=None):
                return True

            def contain(self, reason=None):
                return True
        return Done()


@needs_sandbox
class TestCompositeInnerRuns(unittest.TestCase):
    def test_each_inner_command_runs_in_its_own_closed_host(self):
        """A composite cell resolves each inline command through its own
        `run_instruction`, so each gets its own script host - and each is
        closed when its run returns, before the next one starts."""
        import expr_commands
        import primitives
        import prompt_commands
        from notation import Notation
        backend = _OneCell('skill("limits")\nanswer(limit_substitute(problem))')
        ledger = Ledger()
        sym, notation = primitives.parse_latex(
            r'{lim! \lim_{x \to 2} x^2} + {lim! \lim_{x \to 3} x}')
        alive_at_start = []

        def run(instruction, **kwargs):
            alive_at_start.append([r.host.pid for r in runners])
            return run_instruction(instruction, prewarm=False, **kwargs)
        with captured_runners() as runners, \
                mock.patch.object(agent_do, 'resolve_backend',
                                  lambda **kw: backend):
            resolver = expr_commands.ExprResolver(
                notation, Notation(), prompt_commands.load_commands(),
                ledger, None, run)
            root = resolver(sym)
        self.assertEqual(len(runners), 2)
        self.assertIsNot(runners[0].host, runners[1].host)
        self.assertEqual(alive_at_start, [[], [None]])
        for runner in runners:
            self.assertIsNone(runner.host.pid)
            self.assertEqual(runner.metadata()['cells'], 1)
        self.assertEqual(backend.names, [('run_cell', 'set_open')] * 2)
        self.assertEqual([run['form'] for run in resolver.subruns],
                         ['script', 'script'])
        self.assertEqual([run['final_result'] for run in resolver.subruns],
                         ['4', '3'])
        self.assertTrue(primitives.write_latex(root,
                                               resolver.output_notation))
        self.assertEqual(ledger.replay()['status'], 'verified')


class TestPackaging(unittest.TestCase):
    """Every agent cell now needs the script runner, so an install that
    leaves it behind breaks every do! cell, not only figures."""

    ENGINE = os.path.dirname(os.path.abspath(agent_do.__file__))

    def _runtime_files(self):
        return sorted(
            name for name in os.listdir(self.ENGINE)
            if os.path.isfile(os.path.join(self.ENGINE, name))
            and not name.endswith(('.py', '.pyc'))
            and not name.startswith('.')      # .DS_Store and the like
            and name != 'parser.out')         # ply's gitignored cache

    def test_every_engine_runtime_file_is_package_data(self):
        import fnmatch
        import tomllib
        with open(os.path.join(os.path.dirname(self.ENGINE),
                               'pyproject.toml'), 'rb') as fh:
            config = tomllib.load(fh)
        patterns = config['tool']['setuptools']['package-data']['engine']
        files = self._runtime_files()
        for name in ('models.yaml', 'strategy_routes.yaml',
                     'script_runner.mjs', 'pyodide_runner.mjs',
                     'tikz_runner.mjs'):
            self.assertIn(name, files)
        for name in files:
            self.assertTrue(any(fnmatch.fnmatch(name, pattern)
                                for pattern in patterns), name)

    def test_every_engine_runtime_file_reaches_the_sdist(self):
        import fnmatch
        with open(os.path.join(os.path.dirname(self.ENGINE),
                               'MANIFEST.in')) as fh:
            line = next(line for line in fh
                        if line.startswith('recursive-include engine '))
        patterns = line.split()[2:]
        for name in self._runtime_files():
            self.assertTrue(any(fnmatch.fnmatch(name, pattern)
                                for pattern in patterns), name)


class TestCommandTemplates(unittest.TestCase):
    def test_int_routes_a_derivative_of_an_integral_to_diff(self):
        """A `\\frac{d}{dx}` of an integral reached `int!` and was attacked
        as an integration; the template now names it a differentiation
        goal for `diff`, called on the integral itself."""
        import prompt_commands
        text = prompt_commands.render(
            prompt_commands.load_commands()['int'],
            r'\frac{d}{dx} \int_0^x t^2 \, dt')
        self.assertIn('differentiation goal', text)
        self.assertIn('call `diff` on the integral itself', text)

    def test_no_non_proof_template_names_a_tool_form_call(self):
        """Every non-proof command now runs in the script form, where
        `claim`, `conclude`, `run_tactic`, `load_skill`, `set_result` and
        `comment` do not exist; only `prove!` (tool form) may ask for them.
        A prohibition is not a dependency: `solve!` says "do not call
        `claim`", which is moot in the script form and harmless."""
        import re
        import prompt_commands
        for name, command in prompt_commands.load_commands().items():
            if command.mode == 'prove':
                continue
            text = command.template.replace('do not call `claim`', '')
            for call in ('claim', 'conclude', 'run_tactic', 'load_skill',
                         'set_result', 'comment'):
                self.assertIsNone(re.search(rf'`{call}`|\b{call}\(', text),
                                  f'{name}! names {call}')


#: the cell both tracing tests run: one recorded step, one refused call
_TRACED_CELL = ('h = expand(problem)\n'
                'try:\n'
                '    limit_evaluate(problem, "1")\n'
                'except Refused:\n'
                '    pass\n'
                'answer(h)')


@needs_sandbox
class TestCellTracing(unittest.TestCase):
    """R3: one observation per served tactic call, nested under the cell's
    span on both backends, in the run's one trace."""

    def _assert_nested(self, spans, cell_span):
        self.assertEqual(len({s.context.trace_id for s in spans}), 1)
        tactics = sorted((s for s in spans if s.name.startswith('tactic:')),
                         key=lambda s: s.start_time)
        self.assertEqual([s.name for s in tactics],
                         ['tactic:expand', 'tactic:limit_evaluate'])
        for span in tactics:
            self.assertIsNotNone(span.parent)            # never an orphan
            self.assertEqual(span.parent.span_id,
                             cell_span.context.span_id, span.name)
        done, refused = (json.loads(s.attributes[
            'langfuse.observation.output']) for s in tactics)
        self.assertEqual(done['ok'], True)
        self.assertEqual(done['check'], 'agree')
        self.assertTrue(done['ref'].startswith('@s'))
        self.assertEqual(refused['ok'], False)
        self.assertIn("call skill('limits') first", refused['error'])
        called = json.loads(tactics[1].attributes[
            'langfuse.observation.input'])
        self.assertEqual(called, {'fn': 'limit_evaluate',
                                  'args': ['@goal', '1']})

    def test_codex_tactic_calls_nest_under_the_cells_tool_span(self):
        import observability
        client, exporter = exporting_langfuse(self)
        with mock.patch.object(observability, '_instrument',
                               side_effect=ImportError('no openai-agents')):
            self.assertTrue(observability.setup(client=client))
        transport = codex_transport.TranscriptTransport([
            {'tool': 'run_cell', 'arguments': {'code': _TRACED_CELL}},
            {'message': 'done'}])
        ledger = Ledger()
        res = run_instruction(
            'expand (x+1)^2', ledger=ledger, chain_goal='(x+1)^2',
            prewarm=False,
            backend=codex_backend.CodexBackend(transport=transport))
        self.assertTrue(res['ok'], res.get('error'))
        client.flush()
        spans = exported_spans(exporter)
        cell_span = next(s for s in spans if s.name == 'tool:run_cell')
        self._assert_nested(spans, cell_span)
        self.assertEqual(ledger.replay()['status'], 'verified')

    def test_openrouter_tactic_calls_nest_under_the_sdks_function_span(self):
        import asyncio

        import httpx
        import observability
        from agents import OpenAIChatCompletionsModel, set_tracing_disabled
        from openai import AsyncOpenAI
        from openinference.instrumentation.openai_agents import (
            OpenAIAgentsInstrumentor)
        replies = [
            {'role': 'assistant', 'content': None, 'tool_calls': [{
                'id': 'c1', 'type': 'function', 'function': {
                    'name': 'run_cell',
                    'arguments': json.dumps({'code': _TRACED_CELL})}}]},
            {'role': 'assistant', 'content': 'done'},
        ]

        def handle(request):
            message_data = replies.pop(0)
            return httpx.Response(200, json={
                'id': 'chatcmpl-test', 'object': 'chat.completion',
                'created': 0, 'model': 'test/provider-model',
                'choices': [{'index': 0, 'message': message_data,
                             'finish_reason': ('tool_calls'
                                               if message_data['content']
                                               is None else 'stop')}],
                'usage': {'prompt_tokens': 7, 'completion_tokens': 3,
                          'total_tokens': 10}})
        client, exporter = exporting_langfuse(self)
        http_client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        openai_client = AsyncOpenAI(
            api_key='sk-test', base_url='https://mock.openrouter.test/v1',
            http_client=http_client)
        model = OpenAIChatCompletionsModel(model='test/provider-model',
                                           openai_client=openai_client)
        set_tracing_disabled(False)

        def cleanup():
            OpenAIAgentsInstrumentor().uninstrument()
            set_tracing_disabled(True)
            asyncio.run(openai_client.close())
        self.addCleanup(cleanup)
        self.assertTrue(observability.setup(client=client))
        self.assertTrue(observability.instrumented())
        ledger = Ledger()
        res = run_instruction('expand (x+1)^2', model=model, ledger=ledger,
                              chain_goal='(x+1)^2', prewarm=False)
        self.assertTrue(res['ok'], res.get('error'))
        self.assertFalse(replies)
        client.flush()
        spans = exported_spans(exporter)
        cell_span = next(
            s for s in spans if s.name == 'run_cell'
            and s.attributes.get('openinference.span.kind') == 'TOOL')
        self._assert_nested(spans, cell_span)
        self.assertEqual(ledger.replay()['status'], 'verified')

    def test_a_tracing_failure_never_breaks_a_cell(self):
        import observability
        observability._reset_for_tests()
        self.addCleanup(observability._reset_for_tests)
        with mock.patch.object(observability, '_instrument'):
            observability.setup(client=mock.Mock(
                start_as_current_observation=mock.Mock(
                    side_effect=RuntimeError('langfuse is down'))))
        self.assertTrue(observability.active())
        transport = codex_transport.TranscriptTransport([
            {'tool': 'run_cell', 'arguments': {'code': _TRACED_CELL}},
            {'message': 'done'}])
        ledger = Ledger()
        res = run_instruction(
            'expand (x+1)^2', ledger=ledger, chain_goal='(x+1)^2',
            prewarm=False,
            backend=codex_backend.CodexBackend(transport=transport))
        self.assertTrue(res['ok'], res.get('error'))
        self.assertEqual(res['final_result'], 'x^{2}+2x+1')
        self.assertEqual(ledger.replay()['status'], 'verified')

    def test_with_tracing_off_no_observation_is_opened(self):
        import observability
        observability._reset_for_tests()
        self.addCleanup(observability._reset_for_tests)
        self.assertFalse(observability.active())
        with mock.patch.object(observability, 'child_span') as opened:
            res, _, _ = _run('expand (x+1)^2', [
                [cell(_TRACED_CELL, 'c1')], [message('done')]],
                chain_goal='(x+1)^2')
        self.assertTrue(res['ok'], res.get('error'))
        opened.assert_not_called()
