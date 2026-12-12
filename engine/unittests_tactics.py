#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Registry, progressive-skill, and CLI compatibility tests."""
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout

import agent_do
import primitives
import tactic_registry
import tactic_skills
import toymath_cli
from ledger import Ledger, TRANSFORMING_OPS


class TestTacticRegistry(unittest.TestCase):
    def test_tactics_live_in_their_static_subject_modules(self):
        expected = {
            'core': 'tactics.core',
            'differentiation': 'tactics.differentiation',
            'equations': 'tactics.equations',
            'integration': 'tactics.integration',
            'limits': 'tactics.limits',
            'finite_operators': 'tactics.finite_operators',
            'matrices': 'tactics.matrices',
        }
        for spec in tactic_registry.TACTICS:
            self.assertEqual(spec.function.__module__, expected[spec.skill])
            self.assertFalse(hasattr(primitives, spec.function.__name__))

    def test_registry_is_unique_and_every_skill_exists(self):
        self.assertEqual(len(tactic_registry.BY_NAME),
                         len(tactic_registry.TACTICS))
        self.assertEqual(len(tactic_registry.BY_OP),
                         len(tactic_registry.TACTICS))
        self.assertEqual(tactic_skills.validate(), [])

    def test_transforming_ops_are_derived_from_registry(self):
        expected = {spec.op for spec in tactic_registry.TACTICS
                    if spec.transforming}
        self.assertEqual(TRANSFORMING_OPS, expected)

    def test_registry_invocation_and_replay_share_one_spec(self):
        session = agent_do.DoSession()
        record = tactic_registry.invoke_agent(
            'expand', ['(x+1)^2'], session)
        self.assertTrue(record['ok'])
        self.assertEqual(record['step']['id'], 's1')
        replayed = tactic_registry.replay(record['op'], record['args'])
        self.assertTrue(replayed['ok'])
        self.assertEqual(replayed['result'], record['result'])

    def test_subject_tactic_requires_loaded_skill(self):
        session = agent_do.DoSession()
        refused = tactic_registry.invoke_agent(
            'limit_table', [r'\lim_{n \to \infty} \frac{1}{n}'], session)
        self.assertFalse(refused['ok'])
        self.assertIn('load_skill', refused['error'])
        loaded = agent_do.make_api(session)['load_skill']('limits')
        self.assertIn("Loaded skill 'limits'", loaded)
        accepted = tactic_registry.invoke_agent(
            'limit_table', [r'\lim_{n \to \infty} \frac{1}{n}'], session)
        self.assertTrue(accepted['ok'], accepted.get('error'))

    def test_virtual_loader_resolves_subject_alias_and_tactic_owner(self):
        session = agent_do.DoSession()
        api = agent_do.make_api(session)
        by_subject = api['load_skill']('roots')
        self.assertIn("Loaded skill 'equations'", by_subject)
        self.assertIn("resolved from 'roots'", by_subject)
        self.assertIn('quadratic_roots EXPR VAR', by_subject)
        self.assertIn('equations', session.loaded_skills)

        another = agent_do.DoSession()
        by_tactic = agent_do.make_api(another)['load_skill'](
            'quadratic_roots')
        self.assertIn("Loaded skill 'equations'", by_tactic)
        self.assertIn('equations', another.loaded_skills)

    def test_virtual_loader_unknown_subject_lists_canonical_choices(self):
        reply = agent_do.make_api(agent_do.DoSession())['load_skill'](
            'mystery mathematics')
        self.assertIn('Cannot load skill', reply)
        self.assertIn('available subjects', reply)
        self.assertIn('equations', reply)

    def test_runtime_tool_surface_is_constant_and_small(self):
        tools = agent_do.make_tools(agent_do.DoSession())
        # seven fixed non-plot tools: six since gen 27 plus the run-level
        # open-outcome control. Tactic growth must never grow this list.
        self.assertEqual([tool.name for tool in tools], [
            'load_skill', 'run_tactic', 'comment', 'claim', 'conclude',
            'set_result', 'set_open'])
        prompt = agent_do.build_prompt()
        payload_chars = len(prompt)
        payload_chars += sum(len(json.dumps(tool.params_json_schema,
                                            sort_keys=True))
                             + len(tool.description or '')
                             for tool in tools)
        # Gen 26 baseline was 36,001 characters / 33 tools. Keep enough
        # margin for core guidance without silently returning to that shape.
        self.assertLess(payload_chars, 10000)

    def test_loaded_skill_contains_only_its_generated_interface(self):
        limits = tactic_skills.render('limits')
        self.assertIn('limit_squeeze EXPR LOWER UPPER LOWER_STEP UPPER_STEP',
                      limits)
        self.assertIn('limit_from_sides EXPR LEFT_STEP RIGHT_STEP', limits)
        self.assertNotIn('integrate_by_parts EXPR', limits)
        equations = tactic_skills.render('equations')
        self.assertIn('quadratic_roots EXPR VAR', equations)
        self.assertIn('points_assemble EXPR VAR ROOTS_STEP STEP...',
                      equations)
        self.assertIn('system_assemble TARGET STEP...', equations)
        self.assertIn('cases_assemble TARGET UNION STEP...', equations)
        self.assertNotIn('diff EXPR VAR', equations)

    def test_boundary_term_reduction_steers_to_the_equations_route(self):
        """A reduction formula with a boundary term is outside
        integrate_reduction's structural fence; the skill must route it to
        differentiation plus coefficient matching instead of letting the
        one-tactic scope read as impossibility (live: the agent answered
        `set_open` on a task the equations route had already closed)."""
        integration = tactic_skills.render('integration')
        self.assertIn('boundary term', integration)
        self.assertIn('coefficient matching', integration)
        self.assertIn('system_assemble', integration)
        self.assertIn('never a reason to declare the task open', integration)

    def test_existing_cli_shapes_are_preserved(self):
        parser = toymath_cli.build_parser()
        apply = parser.parse_args(['apply', '2x+3=7', '-', '3'])
        self.assertEqual((apply.cmd, apply.equation, apply.op, apply.arg),
                         ('apply', '2x+3=7', '-', '3'))
        rewrite = parser.parse_args([
            'rewrite', 'x^2-y^2', 'diff_squares',
            '--direction', 'backward'])
        self.assertEqual(rewrite.direction, 'backward')
        self.assertIsNone(rewrite.at)
        at = parser.parse_args([
            'rewrite', '(x^2-1)(x^2-4)', 'diff_squares', '--at', 'x^2-4'])
        self.assertEqual(at.at, 'x^2-4')
        assemble = parser.parse_args([
            'limit_assemble', 'L', '1', '0'])
        self.assertEqual(assemble.values, ['1', '0'])
        roots = parser.parse_args(['quadratic_roots', 'x^2-1', 'x'])
        self.assertEqual((roots.cmd, roots.expr, roots.var),
                         ('quadratic_roots', 'x^2-1', 'x'))
        points = parser.parse_args([
            'points_assemble', 'x^3-3x', 'x', 's2', 's5', 's6'])
        self.assertEqual((points.cmd, points.roots_step, points.value_steps),
                         ('points_assemble', 's2', ['s5', 's6']))
        sides = parser.parse_args([
            'limit_from_sides', 'L', 's6', 's3'])
        self.assertEqual((sides.cmd, sides.left_step, sides.right_step),
                         ('limit_from_sides', 's6', 's3'))
        branch = parser.parse_args([
            'branch', 's2', 'try another route', '--session', 'work.json'])
        self.assertEqual((branch.cmd, branch.from_step, branch.reason),
                         ('branch', 's2', 'try another route'))

    def test_cli_points_assemble_reads_recorded_steps(self):
        from ledger import Ledger
        from tactics import core, differentiation, equations

        path = os.path.join(tempfile.mkdtemp(), 'points.json')
        ledger = Ledger(path)
        ledger.record(differentiation.differentiate('x^3-3x', 'x'))
        ledger.record(equations.quadratic_roots('3x^{2}-3', 'x'))
        for value in ('(-1)^{3}-3(-1)', '(1)^{3}-3(1)'):
            ledger.record(core.evaluate(value))
        ledger.save()
        output = io.StringIO()
        with redirect_stdout(output):
            code = toymath_cli.main([
                'points_assemble', 'x^3-3x', 'x', 's2', 's3', 's4',
                '--session', path])
        self.assertEqual(code, 0)
        rec = json.loads(output.getvalue())
        self.assertTrue(rec['ok'], rec.get('error'))
        self.assertEqual(rec['result'], r'\{(-1,2),(1,-2)\}')
        self.assertEqual(rec['sources'],
                         {'roots': 's2', 'values': ['s3', 's4']})
        self.assertEqual(Ledger(path).replay()['status'], 'verified')

    def test_cli_integrate_improper_reads_recorded_steps(self):
        from ledger import Ledger
        from tactics import core, integration, limits

        path = os.path.join(tempfile.mkdtemp(), 'improper.json')
        ledger = Ledger(path)
        ledger.record(integration.integrate_substitute(
            '\\int \\frac{1}{(2-x) \\sqrt{1-x}} \\, d x', 'x',
            '\\sqrt{1-x}', 'u', '-\\frac{2}{1+u^{2}}'))
        ledger.record(integration.integrate_table(
            ledger.last_result(), 'u'))
        ledger.record(core.substitute(
            ledger.last_result(), 'u', '\\sqrt{1-x}'))
        truncated = integration.integrate_definite(
            '\\int_0^t \\frac{1}{(2-x) \\sqrt{1-x}} \\, d x', 'x',
            ledger.last_result())
        truncated['sources'] = {'antiderivative': 's3'}
        ledger.record(truncated)
        ledger.record(limits.limit_evaluate(
            primitives._limit_latex('t', '1', 'left',
                                    ledger.last_result()),
            '\\frac{\\pi}{2}'))
        ledger.save()
        output = io.StringIO()
        with redirect_stdout(output):
            code = toymath_cli.main([
                'integrate_improper',
                '\\int_0^1 \\frac{d x}{(2-x) \\sqrt{1-x}}', 'x',
                's4', 's5', '--session', path])
        self.assertEqual(code, 0)
        rec = json.loads(output.getvalue())
        self.assertTrue(rec['ok'], rec.get('error'))
        self.assertEqual(rec['result'], '\\frac{\\pi}{2}')
        self.assertEqual(rec['sources'], {'truncated': 's4', 'limit': 's5'})
        self.assertEqual(rec['check']['status'], 'agree')
        saved = Ledger(path)
        self.assertEqual(saved.replay()['status'], 'verified')
        # a forged limit source must fail replay with the named reason
        saved.steps[-1]['sources']['limit'] = 's3'
        report = saved.replay()
        self.assertEqual(report['status'], 'failed')
        self.assertEqual(report['reason'], 'limit provenance mismatch')

    def test_cli_by_parts_definite_closes_the_reflection_family(self):
        from ledger import Ledger
        from tactics import core, integration, limits
        import primitives as P

        path = os.path.join(tempfile.mkdtemp(), 'byparts.json')
        ledger = Ledger(path)
        ledger.record(integration.integrate_power_rule(
            '\\int x^{-n} \\, d x', 'x'))
        ledger.record(core.substitute(
            ledger.last_result(),
            ledger.steps[-1].get('constant') or 'C', '0'))
        v = ledger.last_result()
        uv = integration._uv_latex('\\ln(1+x)', v)
        ledger.record(limits.limit_evaluate(
            P._limit_latex('x', '\\infty', 'two-sided', uv), '0',
            assuming='n > 1'))
        ledger.record(limits.limit_evaluate(
            P._limit_latex('x', '0', 'right', uv), '0',
            assuming='n < 2'))
        vdu = integration._uv_latex(v, '\\frac {1} {x+1}')
        ledger.record(integration.integrate_known(
            f'\\int_0^{{+\\infty}} {vdu} \\, d x', 'x'))
        ledger.save()
        output = io.StringIO()
        with redirect_stdout(output):
            code = toymath_cli.main([
                'integrate_by_parts_definite',
                '\\int_0^{+\\infty} \\frac{\\ln (1+x)}{x^n} d x', 'x',
                '\\ln(1+x)', 'x^{-n}', 's2', 's3', 's4', 's5',
                '--assuming', '1 \\lt n \\land n \\lt 2',
                '--session', path])
        self.assertEqual(code, 0)
        rec = json.loads(output.getvalue())
        self.assertTrue(rec['ok'], rec.get('error'))
        self.assertEqual(rec['check']['status'], 'agree')
        self.assertEqual(rec['sources'],
                         {'antiderivative': 's2', 'upper': 's3',
                          'lower': 's4', 'remaining': 's5'})
        saved = Ledger(path)
        self.assertEqual(saved.replay()['status'], 'verified')
        saved.steps[-1]['sources']['remaining'] = 's1'
        report = saved.replay()
        self.assertEqual(report['status'], 'failed')
        self.assertIn('remaining', report['reason'])

    def _by_parts_chain_session(self):
        """The live `\\int x^2 e^x dx` chain, up to the table hit."""
        from ledger import Ledger
        from tactics import integration

        path = os.path.join(tempfile.mkdtemp(), 'byparts-close.json')
        ledger = Ledger(path)
        ledger.record(integration.integrate_by_parts(
            '\\int x^2 e^x dx', 'x', 'x^2', 'e^x'))
        ledger.record(integration.integrate_by_parts(
            '\\int e^{x} 2x \\, d x', 'x', '2x', 'e^x'))
        ledger.record(integration.integrate_rewrite(
            '\\int e^{x} 2 \\, d x', 'x', '2e^x'))
        ledger.record(integration.integrate_table(
            '\\int 2e^x \\, d x', 'x'))
        ledger.save()
        return path

    def _run_cli(self, argv):
        output = io.StringIO()
        with redirect_stdout(output):
            code = toymath_cli.main(argv)
        return code, json.loads(output.getvalue())

    def test_cli_by_parts_close_folds_and_replays(self):
        from ledger import Ledger

        path = self._by_parts_chain_session()
        # the inner split's value is reached THROUGH integrate_rewrite, so
        # the cited step's input (`\int 2e^x dx`) is not the by-parts
        # remaining integral's spelling (`\int e^{x} 2 dx`) - the link is
        # mechanical integrand equality, which is the shape live runs take
        code, rec = self._run_cli([
            'integrate_by_parts_close', 's2', 's4', '--session', path])
        self.assertEqual(code, 0)
        self.assertTrue(rec['ok'], rec.get('error'))
        self.assertEqual(rec['result'], '2x e^{x} - 2e^x + C')
        self.assertEqual(rec['sources'],
                         {'by_parts': 's2', 'remaining': 's4'})
        self.assertEqual(rec['check']['status'], 'agree')
        code, outer = self._run_cli([
            'integrate_by_parts_close', 's1', 's5', '--session', path])
        self.assertEqual(code, 0)
        self.assertTrue(outer['ok'], outer.get('error'))
        self.assertNotIn('\\int', outer['result'])
        self.assertEqual(outer['absorbed_constant'], 'C')
        saved = Ledger(path)
        self.assertEqual(saved.replay()['status'], 'verified')
        # provenance is load-bearing: repoint the fold at another step and
        # replay must refuse it
        saved.steps[-1]['sources']['remaining'] = 's4'
        report = saved.replay()
        self.assertEqual(report['status'], 'failed')
        self.assertIn('remaining', report['reason'])

    def test_cli_by_parts_close_requires_a_by_parts_step(self):
        path = self._by_parts_chain_session()
        code, rec = self._run_cli([
            'integrate_by_parts_close', 's3', 's4', '--session', path])
        self.assertEqual(code, 1)
        self.assertFalse(rec['ok'])
        self.assertIn('integrate_by_parts', rec['error'])

    def test_cli_by_parts_close_refuses_an_unrelated_value_step(self):
        from ledger import Ledger
        from tactics import integration

        path = self._by_parts_chain_session()
        ledger = Ledger(path)
        ledger.record(integration.integrate_table(
            '\\int \\sin x \\, d x', 'x'))
        ledger.save()
        code, rec = self._run_cli([
            'integrate_by_parts_close', 's2', 's5', '--session', path])
        self.assertEqual(code, 1)
        self.assertFalse(rec['ok'])
        self.assertIn('remaining integral', rec['error'])

    def test_by_parts_close_is_gated_behind_its_own_skill(self):
        integration = tactic_skills.render('integration')
        self.assertIn('integrate_by_parts_close STEP STEP', integration)
        self.assertIn('fold', integration)
        self.assertNotIn('integrate_by_parts_close',
                         tactic_skills.render('limits'))

    def test_cli_integrate_reduction_certifies(self):
        output = io.StringIO()
        with redirect_stdout(output):
            code = toymath_cli.main([
                'integrate_reduction',
                '\\int_0^{\\pi/2} \\cos^{n} x \\, d x = \\frac{n-1}{n} '
                '\\int_0^{\\pi/2} \\cos^{n-2} x \\, d x',
                'x', 'n', '2', '--assuming', 'n > 1'])
        self.assertEqual(code, 0)
        rec = json.loads(output.getvalue())
        self.assertTrue(rec['ok'], rec.get('error'))
        self.assertEqual(rec['check']['status'], 'agree')
        self.assertEqual(rec['assumptions'][0]['constraint'], 'n > 1')

    def test_cli_integrate_improper_requires_the_definite_evaluation(self):
        from ledger import Ledger
        from tactics import core

        path = os.path.join(tempfile.mkdtemp(), 'improper-op.json')
        ledger = Ledger(path)
        ledger.record(core.expand('(x+1)^2'))
        ledger.save()
        output = io.StringIO()
        with redirect_stdout(output):
            code = toymath_cli.main([
                'integrate_improper',
                '\\int_0^1 \\frac{d x}{(2-x) \\sqrt{1-x}}', 'x',
                's1', 's1', '--session', path])
        self.assertEqual(code, 1)
        rec = json.loads(output.getvalue())
        self.assertFalse(rec['ok'])
        self.assertIn('integrate_definite', rec['error'])

    def test_cli_system_assemble_reads_recorded_steps(self):
        from ledger import Ledger
        from tactics import core

        path = os.path.join(tempfile.mkdtemp(), 'system.json')
        ledger = Ledger(path)
        ledger.record(core.expand('x+2-2 = 6-2'))
        ledger.record(core.expand('y+1-1 = 3-1'))
        ledger.save()
        output = io.StringIO()
        with redirect_stdout(output):
            code = toymath_cli.main([
                'system_assemble', 'x+y=6, x-y=2', 's1', 's2',
                '--session', path])
        self.assertEqual(code, 0)
        rec = json.loads(output.getvalue())
        self.assertTrue(rec['ok'], rec.get('error'))
        self.assertEqual(rec['result'], 'x=4,y=2')
        self.assertEqual(rec['sources'], {'assignments': ['s1', 's2']})
        self.assertEqual(rec['check']['status'], 'agree')
        self.assertEqual(Ledger(path).replay()['status'], 'verified')

    def test_cli_system_assemble_reads_value_first_steps(self):
        # the engine's own isolation chain routinely ends "value = unknown";
        # the recorded step must assemble AND replay in that order
        from ledger import Ledger
        from tactics import core

        path = os.path.join(tempfile.mkdtemp(), 'flipped.json')
        ledger = Ledger(path)
        self.assertEqual(ledger.record(core.expand('6-2 = x+2-2'))['result'],
                         '4 = x')
        ledger.record(core.expand('3-1 = y+1-1'))
        ledger.save()
        output = io.StringIO()
        with redirect_stdout(output):
            code = toymath_cli.main([
                'system_assemble', 'x+y=6, x-y=2', 's1', 's2',
                '--session', path])
        self.assertEqual(code, 0)
        rec = json.loads(output.getvalue())
        self.assertTrue(rec['ok'], rec.get('error'))
        self.assertEqual(rec['result'], 'x=4,y=2')
        self.assertEqual(rec['sources'], {'assignments': ['s1', 's2']})
        self.assertEqual(rec['check']['status'], 'agree')
        self.assertEqual(Ledger(path).replay()['status'], 'verified')

    def test_cli_cases_assemble_reads_recorded_steps(self):
        from ledger import Ledger
        from tactics import core

        path = os.path.join(tempfile.mkdtemp(), 'cases.json')
        ledger = Ledger(path)
        target = r'\frac{1}{x} \lt 2'
        for hypothesis in (r'x \gt 0', r'x \lt 0'):
            applied = core.apply_both_sides(target, '*', 'x',
                                            assuming=hypothesis)
            ledger.record(applied)
            cleared = core.expand(applied['result'])
            ledger.record(cleared)
            halved = core.apply_both_sides(cleared['result'], '/', '2')
            ledger.record(halved)
            ledger.record(core.expand(halved['result']))
        ledger.save()
        output = io.StringIO()
        with redirect_stdout(output):
            code = toymath_cli.main([
                'cases_assemble', target,
                r'x \gt \frac{1}{2} \lor x \lt 0', 's4', 's8',
                '--session', path])
        self.assertEqual(code, 0)
        rec = json.loads(output.getvalue())
        self.assertTrue(rec['ok'], rec.get('error'))
        self.assertEqual(rec['sources'], {'cases': ['s4', 's8']})
        self.assertEqual(rec['check']['status'], 'agree')
        self.assertEqual(Ledger(path).replay()['status'], 'verified')

    def test_cli_cases_assemble_accepts_one_conjunction_case(self):
        from ledger import Ledger
        from tactics import core

        path = os.path.join(tempfile.mkdtemp(), 'between.json')
        ledger = Ledger(path)
        target = r'x^2 \lt 1'
        moved = ledger.record(core.apply_both_sides(target, '-', '1'))
        expanded = ledger.record(core.expand(moved['result']))
        factored = ledger.record(core.factor_quadratic(
            expanded['result'], 'x'))
        divided = ledger.record(core.apply_both_sides(
            factored['result'], '/', 'x+1', assuming=r'x \gt -1'))
        cancelled = ledger.record(core.expand(divided['result']))
        shifted = ledger.record(core.apply_both_sides(
            cancelled['result'], '+', '1'))
        endpoint = ledger.record(core.expand(shifted['result']))
        ledger.save()

        output = io.StringIO()
        with redirect_stdout(output):
            code = toymath_cli.main([
                'cases_assemble', target, r'-1 \lt x \lt 1',
                endpoint['id'], '--session', path])
        self.assertEqual(code, 0)
        rec = json.loads(output.getvalue())
        self.assertTrue(rec['ok'], rec.get('error'))
        self.assertEqual(rec['sources'], {'cases': [endpoint['id']]})
        self.assertEqual(rec['result'], r'-1 \lt x \land x \lt 1')
        self.assertEqual(Ledger(path).replay()['status'], 'verified')

    def test_cli_cases_assemble_without_session_refuses(self):
        output = io.StringIO()
        with redirect_stdout(output):
            code = toymath_cli.main([
                'cases_assemble', r'\frac{1}{x} \lt 2',
                r'x \gt \frac{1}{2} \lor x \lt 0', 's4', 's8'])
        rec = json.loads(output.getvalue())
        self.assertFalse(rec['ok'])
        self.assertIn('session', rec['error'])
        self.assertNotEqual(code, 0)

    def test_cli_system_assemble_without_session_refuses(self):
        output = io.StringIO()
        with redirect_stdout(output):
            code = toymath_cli.main(['system_assemble', 'x+y=6', 's1', 's2'])
        rec = json.loads(output.getvalue())
        self.assertFalse(rec['ok'])
        self.assertIn('session', rec['error'])
        self.assertNotEqual(code, 0)

    def test_cli_points_assemble_without_session_refuses(self):
        output = io.StringIO()
        with redirect_stdout(output):
            code = toymath_cli.main([
                'points_assemble', 'x^3-3x', 'x', 's2', 's3', 's4'])
        rec = json.loads(output.getvalue())
        self.assertFalse(rec['ok'])
        self.assertIn('session', rec['error'])
        self.assertNotEqual(code, 0)

    def test_cli_branch_records_and_replays_marker(self):
        from ledger import Ledger
        from tactics import core

        path = os.path.join(tempfile.mkdtemp(), 'branch.json')
        ledger = Ledger(path)
        ledger.record(core.expand('(x+1)^2'))
        ledger.save()
        output = io.StringIO()
        with redirect_stdout(output):
            code = toymath_cli.main([
                'branch', 's1', 'the substitution route stalled',
                '--session', path])
        self.assertEqual(code, 0)
        rec = json.loads(output.getvalue())
        self.assertEqual((rec['op'], rec['from']), ('branch', 's1'))
        loaded = Ledger(path)
        self.assertEqual(loaded.steps[-1]['op'], 'branch')
        self.assertEqual(loaded.replay()['status'], 'verified')

    def test_cli_open_records_replayable_open_outcome(self):
        from ledger import Ledger
        from tactics import core

        path = os.path.join(tempfile.mkdtemp(), 'open.json')
        ledger = Ledger(path)
        ledger.record(core.expand('(x+1)^2'))
        ledger.save()
        output = io.StringIO()
        with redirect_stdout(output):
            code = toymath_cli.main([
                'open', 'a checked lower-bound tactic is missing',
                '--session', path])
        self.assertEqual(code, 0)
        rec = json.loads(output.getvalue())
        self.assertEqual((rec['op'], rec['id']), ('open', 'r1'))
        loaded = Ledger(path)
        self.assertIsNone(loaded.selections[-1]['result'])
        self.assertEqual(loaded.selections[-1]['provenance']['status'],
                         'open')
        self.assertEqual(loaded.replay()['status'], 'verified')
        shown = io.StringIO()
        with redirect_stdout(shown):
            toymath_cli.main(['show', '--session', path])
        self.assertIn('OPEN r1#', shown.getvalue())

    def test_cli_squeeze_session_refuses_sourceless_record(self):
        # the CLI explicit-value squeeze cannot carry step provenance;
        # recording it would produce a session that fails replay, so the
        # ledger refuses at admission and no session file is written
        path = os.path.join(tempfile.mkdtemp(), 'squeeze.json')
        output = io.StringIO()
        with redirect_stdout(output):
            code = toymath_cli.main([
                'limit_squeeze',
                '\\lim_{x \\to 0} x^2 \\sin{\\frac{1}{x}}',
                '(-x^2)', 'x^2', '0', '--session', path])
        self.assertEqual(code, 1)
        rec = json.loads(output.getvalue())
        self.assertFalse(rec['ok'])
        self.assertIn('provenance', rec['error'])
        self.assertFalse(os.path.exists(path))

    def test_cli_markdown_show_uses_persisted_selection_to_fold_path(self):
        from ledger import Ledger
        from tactics import core

        path = os.path.join(tempfile.mkdtemp(), 'topology.json')
        ledger = Ledger(path)
        source = ledger.record(core.expand('(x+1)^2'))
        ledger.record(core.substitute(source['result'], 'x', '1'))
        ledger.record_branch(source['id'], 'numeric detour was not the goal')
        resumed = ledger.record(core.factor_quadratic(
            source['result'], 'x'))
        ledger.record_selection(resumed['result'], {
            'status': 'verified', 'source': 'ledger',
            'step': resumed['id'], 'method': 'exact-result',
        })
        ledger.save()

        output = io.StringIO()
        with redirect_stdout(output):
            code = toymath_cli.main([
                'show', '--format', 'md', '--session', path])
        self.assertEqual(code, 0)
        rendered = output.getvalue()
        self.assertIn('Selected final result `r1` from `s4`', rendered)
        self.assertIn('<details>', rendered)
        self.assertIn('numeric detour was not the goal', rendered)
        self.assertIn('**s2**', rendered)
        self.assertEqual(Ledger(path).replay()['status'], 'verified')

    def test_rewrite_at_flows_through_agent_and_replay(self):
        session = agent_do.DoSession()
        record = tactic_registry.invoke_agent(
            'rewrite',
            ['(x^2-1)(x^2-4)', 'diff_squares', 'forward', 'x^2-4'],
            session)
        self.assertTrue(record['ok'], record.get('error'))
        self.assertEqual(record['at'], 'x^{2}-4')
        self.assertEqual(record['args']['at'], 'x^2-4')
        replayed = tactic_registry.replay(record['op'], record['args'])
        self.assertEqual(replayed['result'], record['result'])
        # records from before the selector replay through the default
        legacy = tactic_registry.replay('rewrite', {
            'expr': 'x^2 - 4', 'lemma': 'diff_squares',
            'direction': 'forward'})
        self.assertTrue(legacy['ok'])
        self.assertEqual(legacy['result'], '(x+2)(x-2)')

    def test_case_hypothesis_flows_through_agent_cli_and_replay(self):
        session = agent_do.DoSession()
        record = tactic_registry.invoke_agent(
            'apply', ['a x \\lt b', '/', 'a', 'a > 0'], session)
        self.assertTrue(record['ok'], record.get('error'))
        self.assertIn('\\lt', record['result'])
        replayed = tactic_registry.replay(record['op'], record['args'])
        self.assertEqual(replayed['result'], record['result'])
        # records from before the hypothesis argument replay unchanged
        legacy = tactic_registry.replay('apply_both_sides', {
            'equation': '2x = 4', 'op': '/', 'arg': '2'})
        self.assertTrue(legacy['ok'])
        self.assertEqual(legacy['result'], '\\frac{2x}{2} = \\frac{4}{2}')

    def test_omitted_optional_argument_may_arrive_as_a_null(self):
        session = agent_do.DoSession()
        record = tactic_registry.invoke_agent(
            'apply', ['2x = 4', '/', '2', None], session)
        self.assertTrue(record['ok'], record.get('error'))
        self.assertNotIn('assuming', record['args'])

    def test_cli_accepts_the_hypothesis_option(self):
        from ledger import Ledger

        def run(*argv):
            output = io.StringIO()
            with redirect_stdout(output):
                toymath_cli.main(list(argv))
            return json.loads(output.getvalue())

        path = os.path.join(tempfile.mkdtemp(), 'cases.json')
        rec = run('apply', 'a x \\lt b', '/', 'a',
                  '--assuming', 'a < 0', '--session', path)
        self.assertTrue(rec['ok'], rec.get('error'))
        self.assertIn('\\gt', rec['result'])
        self.assertEqual([a['text'] for a in rec['assumptions']],
                         ['a \\lt 0'])
        self.assertEqual(Ledger(path).replay()['status'], 'verified')
        verdict = run('equal', '\\sqrt{x^2}', 'x', '--assuming', 'x > 0')
        self.assertEqual(verdict['verdict'], 'yes')
        self.assertIn('under the stated assumptions', verdict['method'])


class TestReferenceSeam(unittest.TestCase):
    """`invoke_agent` resolves `@...` arguments against the session's own
    record; `Ledger.record` and `replay` re-resolve what the step kept."""

    def _session(self, *skills):
        session = agent_do.DoSession()
        session.loaded_skills.update(skills)
        return session

    def _run(self, session, name, *argv):
        return tactic_registry.invoke_agent(name, list(argv), session)

    def _algebra(self):
        session = self._session()
        self.assertTrue(self._run(session, 'expand', '(x+1)^2')['ok'])
        self.assertTrue(self._run(session, 'apply', 'x^2+2x=3', '-',
                                  '3')['ok'])
        return session

    def test_a_reference_argument_is_the_engines_own_text(self):
        session = self._algebra()
        s1, s2 = session.ledger.steps
        whole = self._run(session, 'substitute', '@s1', 'x', '2')
        self.assertTrue(whole['ok'], whole.get('error'))
        self.assertEqual(whole['args']['expr'], s1['result'])
        self.assertEqual(whole['refs'],
                         {'expr': {'step': 's1', 'path': []}})
        self.assertEqual(whole['input_ref'], {'step': 's1', 'path': []})

        side = self._run(session, 'expand', '@s2.lhs')
        self.assertTrue(side['ok'], side.get('error'))
        self.assertEqual(side['input'], 'x^{2}+2x-3')
        self.assertEqual(side['input_ref'],
                         {'step': 's2', 'path': [['lhs']]})

        # only the input-bearing argument decides `input_ref`: a reference
        # on any other argument says nothing about where the input came from
        value = self._run(session, 'substitute', 'x^2+1', 'x', '@s2.rhs')
        self.assertTrue(value['ok'], value.get('error'))
        self.assertEqual(value['args']['value'], '3-3')
        self.assertEqual(value['refs'],
                         {'value': {'step': 's2', 'path': [['rhs']]}})
        self.assertNotIn('input_ref', value)

        steps = session.ledger.steps
        self.assertEqual(steps[2]['refs'], whole['refs'])
        self.assertEqual(steps[3]['input_ref'], side['input_ref'])
        self.assertNotIn('input_ref', steps[4])
        # outside the hash, exactly like `sources`
        self.assertEqual(steps[2]['hash'], ledger_hash(steps[2]))
        self.assertEqual(session.ledger.replay()['status'], 'verified')

    def test_goal_reference_is_the_runs_chain_goal(self):
        session = self._session()
        session.chain_goal = 'x^2+2x=3'
        record = self._run(session, 'apply', '@goal', '-', '@goal.rhs')
        self.assertTrue(record['ok'], record.get('error'))
        self.assertEqual(record['input'], 'x^2+2x=3')
        self.assertEqual(record['refs'], {
            'equation': {'goal': 'x^2+2x=3', 'path': []},
            'arg': {'goal': 'x^2+2x=3', 'path': [['rhs']]}})
        self.assertEqual(record['input_ref'],
                         {'goal': 'x^2+2x=3', 'path': []})
        self.assertEqual(session.ledger.replay()['status'], 'verified')

    def test_step_arguments_take_the_id(self):
        session = self._session('integration')
        split = self._run(session, 'integrate_linearity',
                          r'\int \left(x^2 + 2x\right) \, dx', 'x')
        self.assertTrue(split['ok'], split.get('error'))
        for index in range(2):
            piece = self._run(session, 'integrate_power_rule',
                              f'@s1.piece[{index}]', 'x')
            self.assertTrue(piece['ok'], piece.get('error'))
            self.assertEqual(piece['input'], split['integrals'][index])
            self.assertEqual(piece['input_ref'],
                             {'step': 's1', 'path': [['piece', index]]})
        for bad, needle in ((['@s1.piece[0]', 's2', 's3'],
                             'without a selector'),
                            (['@goal', 's2', 's3'], 'not one'),
                            (['s1', '@s2', '@s9'], 'unknown step')):
            refused = self._run(session, 'integrate_assemble', *bad)
            self.assertFalse(refused['ok'], bad)
            self.assertIn(needle, refused['error'], bad)
        by_reference = self._run(session, 'integrate_assemble',
                                 '@s1', '@s2', '@s3')
        self.assertTrue(by_reference['ok'], by_reference.get('error'))
        # a STEP argument is already an id: `sources` records it, and the
        # step carries no `refs`
        self.assertEqual(by_reference['sources'],
                         {'linearity': 's1',
                          'antiderivatives': ['s2', 's3']})
        self.assertNotIn('refs', by_reference)
        bare = self._run(session, 'integrate_assemble', 's1', 's2', 's3')
        self.assertTrue(bare['ok'], bare.get('error'))
        self.assertEqual(bare['sources'], by_reference['sources'])
        self.assertEqual(session.ledger.replay()['status'], 'verified')

    def test_refused_references_never_reach_the_parser(self):
        import references
        session = self._algebra()
        session.ledger.record_comment('a note')            # s3
        cases = (('@s1.foo', references.USAGE),
                 ('@ s1', references.USAGE),
                 ('@s9', "unknown step 's9'"),
                 ('@s3', 'not a transforming step'),
                 ('@goal', 'this run has none'),
                 ('@s1.term[7]', 'out of range'),
                 ('@s1.lhs', 'not a relation'))
        for spelling, needle in cases:
            refused = self._run(session, 'expand', spelling)
            self.assertFalse(refused['ok'], spelling)
            self.assertIn(needle, refused['error'], spelling)
            self.assertNotIn('illegal', refused['error'].lower(), spelling)
        self.assertEqual(len(session.ledger.steps), 3)
        # a bad reference is the dispatcher's bookkeeping, like a malformed
        # argument list: it names its own repair and is not a refused move
        self.assertFalse(session.refusal_in_the_way())

    def test_no_session_no_reference(self):
        from types import SimpleNamespace
        context = SimpleNamespace(ledger=None, loaded_skills={'core'},
                                  record=lambda result: result)
        refused = tactic_registry.invoke_agent('expand', ['@s1'], context)
        self.assertFalse(refused['ok'])
        self.assertIn('no session ledger', refused['error'])
        typed = tactic_registry.invoke_agent('expand', ['(x+1)^2'], context)
        self.assertTrue(typed['ok'], typed.get('error'))

    def test_a_variadic_expression_argument_takes_no_reference(self):
        import references
        spec = tactic_registry.TacticSpec(
            'probe', 'probe', 'core', 'probe', lambda values: values,
            (tactic_registry._arg('values', 'VALUE', 'values', nargs='+'),))
        session = self._algebra()
        with self.assertRaises(references.RefusedReference):
            tactic_registry._resolve_references(spec, ['x', '@s1'],
                                                session)

    def test_admission_re_resolves_every_reference(self):
        session = self._algebra()
        good = primitives_result(session, 'substitute', '@s1', 'x', '2')
        for tamper, needle in (
                (lambda r: r['refs']['expr'].update(step='s2'),
                 'resolves to'),
                (lambda r: r.update(input_ref={'step': 's2', 'path': []}),
                 'not one of'),
                (lambda r: r.update(refs={'expr': {'step': 's5',
                                                   'path': []}}),
                 'unknown step'),
                (lambda r: r.pop('refs'), 'input_ref without refs')):
            result = json.loads(json.dumps(good))
            tamper(result)
            with self.assertRaises(ValueError) as caught:
                session.ledger.record(result)
            self.assertIn('reference invalid', str(caught.exception))
            self.assertIn(needle, str(caught.exception))
        self.assertEqual(len(session.ledger.steps), 2)
        session.ledger.record(good)
        self.assertEqual(session.ledger.replay()['status'], 'verified')

    def _saved(self):
        session = self._algebra()
        self.assertTrue(self._run(session, 'substitute', '@s1', 'x',
                                  '2')['ok'])
        path = os.path.join(tempfile.mkdtemp(), 'refs.json')
        session.ledger.save(path)
        with open(path, encoding='utf-8') as fh:
            return path, json.load(fh)

    def _replay(self, path, data):
        with open(path, 'w', encoding='utf-8') as fh:
            json.dump(data, fh)
        return Ledger(path).replay()

    def test_replay_fails_when_a_reference_is_edited_to_another_step(self):
        path, data = self._saved()
        self.assertEqual(self._replay(path, data)['status'], 'verified')
        data['steps'][2]['refs']['expr']['step'] = 's2'
        data['steps'][2]['input_ref']['step'] = 's2'
        report = self._replay(path, data)
        self.assertEqual(report['status'], 'failed')
        self.assertEqual(report['step'], 's3')
        self.assertTrue(report['reason'].startswith('reference invalid'),
                        report)

    def test_replay_fails_when_text_is_edited_under_an_intact_reference(self):
        path, data = self._saved()
        # an equal respelling: the re-run tactic would agree with the
        # recorded result, so only the reference check can catch it
        data['steps'][2]['args']['expr'] = 'x^2+2x+1'
        control = json.loads(json.dumps(data))
        del control['steps'][2]['refs'], control['steps'][2]['input_ref']
        self.assertEqual(self._replay(path, control)['status'], 'verified')
        report = self._replay(path, data)
        self.assertEqual(report['status'], 'failed')
        self.assertIn('reference invalid', report['reason'])

    def test_replay_fails_on_a_misplaced_input_ref_or_a_forward_reference(
            self):
        path, data = self._saved()
        moved = json.loads(json.dumps(data))
        moved['steps'][2]['input_ref'] = {'step': 's2', 'path': []}
        self.assertIn('not one of',
                      self._replay(path, moved).get('reason', ''))
        forward = json.loads(json.dumps(data))
        forward['steps'][2]['refs']['expr']['step'] = 's3'
        self.assertIn("unknown step 's3'",
                      self._replay(path, forward).get('reason', ''))

    def test_a_ledger_without_references_is_unchanged(self):
        session = self._algebra()
        self.assertTrue(self._run(session, 'substitute',
                                  session.ledger.steps[0]['result'], 'x',
                                  '2')['ok'])
        keys = {'id', 'continues', 'hash', 'op', 'args', 'input', 'result',
                'assumptions', 'check', 'run'}
        for step in session.ledger.steps:
            self.assertLessEqual(set(step), keys, step['id'])
        path = os.path.join(tempfile.mkdtemp(), 'typed.json')
        session.ledger.save(path)
        with open(path, encoding='utf-8') as fh:
            text = fh.read()
        self.assertNotIn('"refs"', text)
        self.assertNotIn('"input_ref"', text)
        self.assertEqual(Ledger(path).replay()['status'], 'verified')


#: One known-good call per transforming tactic without an agent handler, in
#: agent-argument order. The test below cites EVERY argument by reference,
#: so admission (which re-resolves each one against `args[name]`) is shown
#: to accept a referenced call for each tactic, not discovered live. A new
#: transforming tactic must add a row here.
REFERENCE_EXAMPLES = {
    'substitute': ['x^2+1', 'x', '2'],
    'apply': ['x = 2', '^', '2'],
    'expand': ['(x+1)^2'],
    'collect': ['x^2 + 2x + a x + a', 'x'],
    'evaluate': ['5!'],
    'rewrite': ['x^2 - 4', 'diff_squares', 'forward'],
    'rewrite_as': ['x+1 = 2', '1+x = 2'],
    'factor_gcd': ['6x^2 + 9x'],
    'factor_quadratic': ['x^{2}+2x+1', 'x'],
    'diff': ['x^{2}', 'x'],
    'quadratic_roots': ['x^2-1', 'x'],
    'match_coefficients': ['1=A t^2+B t+C', 't'],
    'integrate_power_rule': ['x^2', 'x'],
    'integrate_table': ['e^x', 'x'],
    'integrate_by_parts': ['x e^x', 'x', 'x', 'e^x'],
    'integrate_substitute': ['2x\\cos(x^2)', 'x', 'x^2', 'u', '\\cos(u)'],
    'integrate_rewrite': ['\\int e^{x} 2 \\, d x', 'x', '2e^x'],
    'integrate_linearity': ['\\int (x+x^2) \\, d x', 'x'],
    'integrate_known': ['\\int_0^{+\\infty} \\frac{x^{s-1}}{1+x} \\, d x',
                        'x'],
    'integrate_reduction': [
        '\\int_0^{\\pi/2} \\cos^{n} x \\, d x = \\frac{n-1}{n} '
        '\\int_0^{\\pi/2} \\cos^{n-2} x \\, d x', 'x', 'n', '2', 'n > 1'],
    'limit_rewrite': ['\\lim_{x \\to 1} \\frac{x^2-1}{x-1}', 'x+1'],
    'limit_substitute': ['\\lim_{x \\to 0} x'],
    'limit_linearity': ['\\lim_{x \\to 0} (\\frac{\\sin x}{x}+x^2)'],
    'limit_table': ['\\lim_{x \\to \\infty} 7'],
    'limit_evaluate': ['\\lim_{x \\to \\frac{\\pi}{2}^-} \\cos x', '0'],
    'limit_lhopital': ['\\lim_{x \\to 0} \\frac{e^x-1}{x}'],
    'sum_from_ellipsis': [
        '\\frac{1}{1 \\cdot 2}+\\frac{1}{2 \\cdot 3}+\\ldots+'
        '\\frac{1}{n(n+1)}', '\\sum_{k=1}^{n} \\frac{1}{k(k+1)}'],
    'prod_from_ellipsis': [
        '\\frac{1}{2} \\cdot \\frac{3}{4} \\ldots \\frac{2n-1}{2n}',
        '\\prod_{k=1}^{n} \\frac{2k-1}{2k}'],
    'sum_rewrite': ['\\sum_{k=2}^{n} \\frac{k^2-1}{k-1}', 'k+1'],
    'sum_telescope': ['\\sum_{k=1}^{n} k', '-\\frac{k(k-1)}{2}'],
    'series_partial_sums': ['\\sum_{k=0}^{\\infty} \\frac{n}{2^k}'],
    'sum_closed_form': ['\\sum_{k=1}^{n} k', '\\frac{n(n+1)}{2}'],
    'prod_closed_form': ['\\prod_{k=1}^{n} k', 'n!'],
    'series_converges': ['\\sum_{n=0}^{\\infty} (\\frac{1}{2})^n',
                         '\\frac{1}{2^n}'],
    'sum_expand': ['\\sum_{k=1}^{3} k'],
    'prod_expand': ['\\prod_{k=1}^{3} k'],
    'mat_add': ['\\pmatrix{1 & 2 \\cr 3 & 4} + \\pmatrix{5 & 6 \\cr 7 & 8}'],
    'mat_scale': ['-\\pmatrix{1 & 2 \\cr 3 & 4}'],
    'mat_mul': ['\\pmatrix{0 & 1 \\cr 0 & 0} \\pmatrix{0 & 0 \\cr 1 & 0}'],
    'transpose': ['\\pmatrix{1 & 2 \\cr 3 & 4}'],
    'det_2x2': ['\\pmatrix{1 & 2 \\cr 3 & 4}'],
}


class TestEveryTacticTakesReferences(unittest.TestCase):
    """Every non-STEP argument of every transforming tactic is recorded
    verbatim under its own name, so a call that cites it is admitted.

    The cited values are PLANTED as recorded results (appended directly,
    not by a tactic): what is under test is admission's re-resolution, not
    how the values were produced, so these ledgers are not replayed."""

    ALL_SKILLS = ('integration', 'equations', 'limits', 'finite_operators',
                  'matrices', 'differentiation')

    def _session(self):
        session = agent_do.DoSession()
        session.loaded_skills.update(self.ALL_SKILLS)
        return session

    @staticmethod
    def _plant(session, *texts):
        """Recorded results to cite; returns their `@sN` spellings."""
        spellings = []
        for text in texts:
            step_id = f's{len(session.ledger.steps) + 1}'
            session.ledger.steps.append({
                'id': step_id, 'continues': None, 'hash': 'planted',
                'op': 'rewrite_as', 'args': {}, 'input': text,
                'result': text, 'assumptions': [],
                'check': {'status': 'exact'}})
            spellings.append('@' + step_id)
        return spellings

    def _assert_cited(self, session, name, record, argv, cited):
        self.assertTrue(record.get('ok'), (name, record.get('error')))
        self.assertIn('step', record, name)
        spec = tactic_registry.describe(name)
        names = [arg.name for arg in spec.agent_args]
        self.assertEqual(set(record['refs']),
                         {names[i] for i in cited}, name)
        for index in cited:
            self.assertEqual(record['args'][names[index]], argv[index],
                             (name, names[index]))
        self.assertEqual(session.ledger.steps[-1]['refs'], record['refs'])

    def test_every_transforming_tactic_has_an_example(self):
        expected = {spec.name for spec in tactic_registry.TACTICS
                    if spec.transforming and spec.agent_handler is None}
        self.assertEqual(set(REFERENCE_EXAMPLES), expected)

    def test_every_argument_by_reference_is_admitted(self):
        failures = []
        for name, argv in REFERENCE_EXAMPLES.items():
            session = self._session()
            cited = self._plant(session, *argv)
            record = tactic_registry.invoke_agent(name, cited, session)
            try:
                self._assert_cited(session, name, record, argv,
                                   range(len(argv)))
            except AssertionError as exc:
                failures.append(f'{name}: {exc}')
        self.assertEqual(failures, [])

    def test_integrate_definite_by_reference(self):
        session = self._session()
        self.assertTrue(tactic_registry.invoke_agent(
            'integrate_power_rule', ['x^{2}', 'x'], session)['ok'])
        argv = ['\\int_0^1 x^{2} \\, dx', 'x']
        cited = self._plant(session, *argv)
        record = tactic_registry.invoke_agent(
            'integrate_definite', cited + ['s1'], session)
        self._assert_cited(session, 'integrate_definite', record, argv,
                           range(2))
        self.assertEqual(record['sources'], {'antiderivative': 's1'})

    def test_integrate_improper_by_reference(self):
        from tactics import core, integration, limits
        session = self._session()
        ledger = session.ledger
        ledger.record(integration.integrate_substitute(
            '\\int \\frac{1}{(2-x) \\sqrt{1-x}} \\, d x', 'x',
            '\\sqrt{1-x}', 'u', '-\\frac{2}{1+u^{2}}'))
        ledger.record(integration.integrate_table(ledger.last_result(), 'u'))
        ledger.record(core.substitute(ledger.last_result(), 'u',
                                      '\\sqrt{1-x}'))
        truncated = integration.integrate_definite(
            '\\int_0^t \\frac{1}{(2-x) \\sqrt{1-x}} \\, d x', 'x',
            ledger.last_result())
        truncated['sources'] = {'antiderivative': 's3'}
        ledger.record(truncated)
        ledger.record(limits.limit_evaluate(
            primitives._limit_latex('t', '1', 'left', ledger.last_result()),
            '\\frac{\\pi}{2}'))
        argv = ['\\int_0^1 \\frac{d x}{(2-x) \\sqrt{1-x}}', 'x']
        cited = self._plant(session, *argv)
        record = tactic_registry.invoke_agent(
            'integrate_improper', cited + ['s4', 's5'], session)
        self._assert_cited(session, 'integrate_improper', record, argv,
                           range(2))

    def test_integrate_by_parts_definite_by_reference(self):
        from tactics import core, integration, limits
        session = self._session()
        ledger = session.ledger
        ledger.record(integration.integrate_power_rule(
            '\\int x^{-n} \\, d x', 'x'))
        ledger.record(core.substitute(
            ledger.last_result(), ledger.steps[-1].get('constant') or 'C',
            '0'))
        v = ledger.last_result()
        uv = integration._uv_latex('\\ln(1+x)', v)
        ledger.record(limits.limit_evaluate(
            primitives._limit_latex('x', '\\infty', 'two-sided', uv), '0',
            assuming='n > 1'))
        ledger.record(limits.limit_evaluate(
            primitives._limit_latex('x', '0', 'right', uv), '0',
            assuming='n < 2'))
        vdu = integration._uv_latex(v, '\\frac {1} {x+1}')
        ledger.record(integration.integrate_known(
            f'\\int_0^{{+\\infty}} {vdu} \\, d x', 'x'))
        argv = ['\\int_0^{+\\infty} \\frac{\\ln (1+x)}{x^n} d x', 'x',
                '\\ln(1+x)', 'x^{-n}', '1 \\lt n \\land n \\lt 2']
        e, var, u, dv, assuming = self._plant(session, *argv)
        record = tactic_registry.invoke_agent(
            'integrate_by_parts_definite',
            [e, var, u, dv, 's2', 's3', 's4', 's5', assuming], session)
        self.assertTrue(record.get('ok'), record.get('error'))
        names = ['expr', 'var', 'u', 'dv', 'assuming']
        self.assertEqual(set(record['refs']), set(names))
        for name, text in zip(names, argv):
            self.assertEqual(record['args'][name], text, name)


def ledger_hash(step):
    import ledger
    return ledger._step_hash(step['op'], step.get('input') or '',
                             step.get('result') or '')


def primitives_result(session, name, *argv):
    """A tactic's record with its references attached, NOT recorded."""
    spec = tactic_registry.describe(name)
    resolved, refs = tactic_registry._resolve_references(
        spec, list(argv), session)
    values = tactic_registry._parse_ordered(spec, resolved, 'agent')
    import references
    return references.annotate(tactic_registry._call(spec, values), refs,
                               [arg.name for arg in spec.agent_args])


if __name__ == '__main__':
    unittest.main()
