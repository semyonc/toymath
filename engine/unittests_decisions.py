"""Decision records with coverage (CHAIN.md Design 1, Session plan step 3).

A decision is an annotation the agent opens before the moves that serve it;
coverage is what the ledger established under it, computed from the records.
Annotation, never authority: these tests pin that a ledger with decisions
replays with the verdicts of the same ledger without them, that older
ledgers load unchanged, that designation never reads a decision, and that
an intent no step covers renders as proposed.
"""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import agent_do  # noqa: E402
import decisions  # noqa: E402
import tactic_registry  # noqa: E402
from ledger import Ledger, _decision_hash  # noqa: E402
from tactics import core as Core  # noqa: E402
from unittests_do import tool_form_for_module  # noqa: E402


#: The tests here drive `run_tactic` through scripted backends: they keep the
#: tool form through the test-side setting rather than being ported.
_TOOL_FORM = tool_form_for_module()


def setUpModule():
    _TOOL_FORM.start()


def tearDownModule():
    _TOOL_FORM.stop()


def api_for(session):
    return agent_do.make_api(session)


def call(api, tactic, args):
    return json.loads(api['run_tactic'](tactic, args))


class TestDecideTactic(unittest.TestCase):
    def test_registry_entry_is_core_and_non_transforming(self):
        spec = tactic_registry.BY_NAME['decide']
        self.assertEqual(spec.skill, 'core')
        self.assertEqual(spec.op, 'decision')
        self.assertFalse(spec.transforming)
        self.assertNotIn('decision', tactic_registry.TRANSFORMING_OPS)
        # the model-facing tool list did not grow
        tools = agent_do.make_tools(agent_do.DoSession())
        self.assertEqual([t.name for t in tools], [
            'load_skill', 'run_tactic', 'comment', 'claim', 'conclude',
            'set_result', 'set_open'])

    def test_decide_records_an_annotation_and_tags_later_steps(self):
        seen = []
        session = agent_do.DoSession(on_step=seen.append)
        api = api_for(session)
        rec = call(api, 'decide', ['expand the square to expose the '
                                   'linear term', None, 'x^2+2x+1'])
        self.assertTrue(rec['ok'], rec)
        self.assertEqual(rec['id'], 's1')
        self.assertIn('proposed', rec['coverage'])
        step = session.ledger.steps[0]
        self.assertEqual(step['op'], 'decision')
        self.assertIsNone(step['input'])
        self.assertIsNone(step['result'])
        self.assertEqual(step['check'], {'status': 'note'})
        self.assertEqual(step['args']['produces'], 'x^2+2x+1')
        self.assertEqual(step['hash'], _decision_hash(step['args']))
        self.assertEqual(seen[0]['op'], 'decision')  # streamed like a note
        expanded = call(api, 'expand', ['(x+1)^2'])
        self.assertTrue(expanded['ok'])
        self.assertEqual(session.ledger.steps[1]['decision'], 's1')
        note = json.loads(api['comment']('now isolate x'))
        self.assertTrue(note['ok'])
        self.assertEqual(session.ledger.steps[2]['decision'], 's1')
        # a step tag is outside the step hash: same op/input/result, same hash
        bare = Ledger()
        twin = bare.record(Core.expand('(x+1)^2'))
        self.assertEqual(twin['hash'], session.ledger.steps[1]['hash'])
        self.assertNotIn('decision', twin)

    def test_intent_is_required_and_consumes_must_be_earlier(self):
        session = agent_do.DoSession()
        api = api_for(session)
        self.assertFalse(call(api, 'decide', ['   '])['ok'])
        bad = call(api, 'decide', ['build on nothing', None, None, 's9'])
        self.assertFalse(bad['ok'])
        self.assertIn('not an earlier decision', bad['error'])
        first = call(api, 'decide', ['first stage'])
        second = call(api, 'decide', ['second stage', '', '', first['id']])
        self.assertTrue(second['ok'], second)
        self.assertEqual(session.ledger.steps[-1]['args']['consumes'],
                         [first['id']])
        # decisions are run-scoped: a new run cannot consume an old one
        later = agent_do.DoSession(ledger=session.ledger)
        api2 = api_for(later)
        cross = call(api2, 'decide', ['next cell', '', '', first['id']])
        self.assertFalse(cross['ok'])

    def test_a_decision_is_not_provenance_and_does_not_end_query_only(self):
        session = agent_do.DoSession()
        api = api_for(session)
        call(api, 'decide', ['state the plan only'])
        res = json.loads(api['set_result']('x = 2'))
        self.assertEqual(res['provenance']['status'], 'unverified')


class TestCoverage(unittest.TestCase):
    def test_supported_when_checked_steps_reach_what_it_declares(self):
        session = agent_do.DoSession()
        api = api_for(session)
        call(api, 'decide', ['expand the square', '(x+1)^2', 'x^2+2x+1'])
        call(api, 'expand', ['(x+1)^2'])
        json.loads(api['set_result']('x^{2}+2x+1'))
        cov = decisions.coverage(session.ledger, run=session.run,
                                 outcome='result')
        self.assertEqual(len(cov), 1)
        entry = cov[0]
        self.assertEqual(entry['verdict'], 'supported')
        self.assertEqual(entry['steps'], ['s2'])
        self.assertEqual(entry['on_spine'], ['s2'])
        self.assertTrue(entry['target_covered'])
        self.assertTrue(entry['produces_covered'])
        self.assertEqual(entry['status'], 'closed')
        self.assertEqual(entry['segments'][0]['from'], '(x+1)^2')
        self.assertIn("supported by s2", decisions.badge(entry))
        self.assertIn("on the answer's chain", decisions.badge(entry))

    def test_planted_five_move_intent_over_one_step_is_proposed(self):
        session = agent_do.DoSession()
        api = api_for(session)
        call(api, 'decide', [
            'substitute u = x^4, split the range at 1, reflect the tail, '
            'differentiate twice under the integral sign and assemble',
            None, '\\frac{3\\sqrt{2}\\pi^{3}}{64}'])
        call(api, 'expand', ['(x+1)^2'])
        cov = decisions.coverage(session.ledger, run=session.run)
        self.assertEqual(cov[0]['verdict'], 'proposed')
        self.assertIn('no recorded step reaches what it declares',
                      cov[0]['why'])
        self.assertTrue(decisions.badge(cov[0]).startswith('proposed'))

    def test_no_step_under_it_is_proposed_and_refusals_are_counted(self):
        session = agent_do.DoSession()
        api = api_for(session)
        call(api, 'decide', ['integrate by a substitution that will fail'])
        refused = call(api, 'expand', ['\\frac{x^{2}}{(1-x^{2})^{3}'])
        self.assertFalse(refused['ok'])
        cov = decisions.coverage(session.ledger, run=session.run,
                                 refusals=session._decision_refusals)
        self.assertEqual(cov[0]['verdict'], 'proposed')
        self.assertEqual(cov[0]['refused'], 1)
        self.assertEqual(cov[0]['steps'], [])

    def test_left_open_carries_the_reason_and_next_decision_closes(self):
        session = agent_do.DoSession()
        api = api_for(session)
        call(api, 'decide', ['first stage'])
        call(api, 'expand', ['(x+1)^2'])
        call(api, 'decide', ['second stage needs a move that is missing'])
        opened = json.loads(api['set_open'](
            'differentiation under the integral sign has no checked move'))
        self.assertTrue(opened['ok'])
        cov = decisions.coverage(
            session.ledger, run=session.run, outcome='open',
            open_reason='differentiation under the integral sign has no '
                        'checked move')
        self.assertEqual([c['status'] for c in cov], ['closed', 'left open'])
        self.assertIn('no checked move', cov[1]['reason'])
        self.assertEqual(cov[1]['verdict'], 'proposed')

    def test_partly_unchecked_when_a_step_under_it_was_skipped(self):
        ledger = Ledger()
        d = ledger.record_decision({'intent': 'name it'}, run=1)
        skipped = dict(Core.expand('(x+1)^2'))
        skipped['check'] = {'status': 'skipped'}
        ledger.record(skipped, run=1, decision=d['id'])
        cov = decisions.coverage(ledger, run=1)
        self.assertEqual(cov[0]['verdict'], 'partly unchecked')
        self.assertIn('1 skipped', decisions.badge(cov[0]))

    def test_coverage_is_run_scoped(self):
        ledger = Ledger()
        ledger.record_decision({'intent': 'cell one'}, run=1)
        ledger.record(Core.expand('(x+1)^2'), run=1, decision='s1')
        ledger.record_decision({'intent': 'cell two'}, run=2)
        self.assertEqual([c['id'] for c in decisions.coverage(ledger, run=2)],
                         ['s3'])
        self.assertEqual(len(decisions.coverage(ledger)), 2)
        self.assertEqual(decisions.coverage(Ledger()), [])


class TestNeverAuthority(unittest.TestCase):
    def chains(self):
        with_d = Ledger()
        d = with_d.record_decision({'intent': 'expand then isolate',
                                    'produces': 'x^2+2x+1'}, run=1)
        without = Ledger()
        for ledger, dec in ((with_d, d['id']), (without, None)):
            a = ledger.record(Core.expand('(x+1)^2'), run=1, decision=dec)
            ledger.record(Core.apply_both_sides(
                a['result'] + ' = 0', '-', '1'), run=1, decision=dec)
        return with_d, without

    def test_replay_verdicts_are_identical_with_and_without_decisions(self):
        with_d, without = self.chains()
        rep_with, rep_without = with_d.replay(), without.replay()
        self.assertEqual(rep_with['status'], 'verified')
        self.assertEqual(rep_with['status'], rep_without['status'])
        # the transforming records agree field by field, tag aside
        for a, b in zip([s for s in with_d.steps if s['op'] != 'decision'],
                        without.steps):
            self.assertEqual({k: v for k, v in a.items()
                              if k not in ('id', 'decision')},
                             {k: v for k, v in b.items() if k != 'id'})

    def test_replay_rejects_a_tampered_decision_but_reads_nothing_else(self):
        with_d, _ = self.chains()
        with_d.steps[0]['args']['intent'] = 'a different story'
        rep = with_d.replay()
        self.assertEqual(rep['status'], 'failed')
        self.assertIn('decision hash mismatch', rep['reason'])
        with_d.steps[0]['hash'] = _decision_hash(with_d.steps[0]['args'])
        self.assertEqual(with_d.replay()['status'], 'verified')
        # a decision that carries a result is not a decision
        with_d.steps[0]['result'] = 'x'
        self.assertIn('transforming fields', with_d.replay()['reason'])

    def test_designation_and_topology_ignore_decisions(self):
        a = agent_do.DoSession()
        b = agent_do.DoSession()
        api_a, api_b = api_for(a), api_for(b)
        call(api_a, 'decide', ['expand it', None, 'x^2+2x+1'])
        for api in (api_a, api_b):
            call(api, 'expand', ['(x+1)^2'])
        sel_a = json.loads(api_a['set_result']('x^{2}+2x+1'))
        sel_b = json.loads(api_b['set_result']('x^{2}+2x+1'))
        self.assertEqual(sel_a['provenance']['status'],
                         sel_b['provenance']['status'])
        self.assertEqual(sel_a['provenance']['method'],
                         sel_b['provenance']['method'])
        ta, tb = (a.ledger.presentation_topology(),
                  b.ledger.presentation_topology())
        self.assertEqual(len(ta['spine']), len(tb['spine']))
        self.assertEqual(ta['abandoned_paths'], tb['abandoned_paths'])
        # a decision never resolves or blocks a branch marker
        api = api_for(a)
        marker = json.loads(api['comment']('go back', 's2'))
        self.assertEqual(marker['op'], 'branch')
        self.assertFalse(call(api, 'decide', ['while a marker is pending'])
                         ['ok'] is False)  # recorded; markers ignore it
        self.assertEqual(a.ledger._pending_branch(None, a.run)['id'],
                         marker['id'])

    def test_older_ledger_file_loads_and_replays_unchanged(self):
        ledger = Ledger()
        ledger.record(Core.expand('(x+1)^2'))
        ledger.record_comment('old style note')
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'old.json')
            ledger.save(path)
            loaded = Ledger(path)
            self.assertEqual(loaded.replay()['status'], 'verified')
            self.assertEqual(decisions.coverage(loaded), [])
            self.assertNotIn('decision', loaded.steps[0])
            self.assertNotIn('decisions', loaded.data)
            # and a ledger with decisions round-trips through the file
            loaded.record_decision({'intent': 'new style'}, run=3)
            loaded.record(Core.expand('(y+1)^2'), run=3, decision='s3')
            loaded.save()
            again = Ledger(path)
            self.assertEqual(again.replay()['status'], 'verified')
            self.assertEqual(again.steps[3]['decision'], 's3')


class TestRendering(unittest.TestCase):
    def test_text_and_markdown_renderers_show_the_badge(self):
        ledger = Ledger()
        ledger.record_decision({'intent': 'expand the square',
                                'produces': 'x^2+2x+1'}, run=1)
        ledger.record(Core.expand('(x+1)^2'), run=1, decision='s1')
        ledger.record_decision({'intent': 'a plan with no step'}, run=1)
        text = ledger.render()
        self.assertIn('decision: expand the square', text)
        self.assertIn('supported by s2', text)
        self.assertIn('proposed — no recorded step establishes this', text)
        md = ledger.render_markdown()
        self.assertIn('*decision* — expand the square', md)
        self.assertIn('**proposed — no recorded step establishes this**', md)

    def test_notebook_run_result_carries_coverage_and_renders_it(self):
        from unittests_do import ScriptedModel, tool_call, message
        script = [
            [tool_call('decide', {'intent': 'expand the square',
                                  'produces': 'x^2+2x+1'}, 'c1')],
            [tool_call('expand', {'expr': '(x+1)^2'}, 'c2')],
            [tool_call('decide', {'intent': 'an intent nothing serves'},
                       'c3')],
            [message('Expanded.')],
        ]
        res = agent_do.run_instruction('expand (x+1)^2',
                                       model=ScriptedModel(script))
        self.assertTrue(res['ok'], res.get('error'))
        cov = res['decisions']
        self.assertEqual([c['verdict'] for c in cov],
                         ['supported', 'proposed'])
        self.assertEqual(cov[0]['status'], 'closed')
        from mathShell import MathShell
        html = MathShell.render_do_decisions(cov)
        self.assertIn('expand the square', html)
        self.assertIn('supported by s2', html)
        self.assertIn('proposed', html)
        self.assertIsNone(MathShell.render_do_decisions([]))
        # the live log line for the decision itself
        line = MathShell.render_do_step(MathShell, res['steps'][0])
        self.assertIn('<strong>decision</strong>', line)
        self.assertIn('expand the square', line)


if __name__ == '__main__':
    unittest.main()
