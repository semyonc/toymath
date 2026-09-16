"""Decision records — the agent's stated intents, and their COVERAGE.

A decision is a ledger annotation the agent opens before the moves that
serve it: an ``intent`` in its own words (which sub-object, why), an
optional ``target`` (the LaTeX sub-object it acts on), an optional
``produces`` (what the stage hands on) and optional ``consumes`` (earlier
decisions it builds on). Every step recorded while a decision is current
carries that decision's id.

An intent is a CLAIM until steps cover it. Coverage is what the recorded
steps under a decision actually established, computed from the ledger by
the same readers designation already uses (`covers_goal`, `_chain_links`,
the presentation spine). It is rendered beside every decision — *supported
by s4–s5* or *proposed: no recorded step establishes this* — so an
unsupported story never reads as better checked than the free text it
replaces.

Annotation, never authority: nothing here enters replay verification,
provenance, designation or a verdict. A wrong, missing or fanciful
decision cannot make a step admissible or inadmissible.
"""
from collections import Counter


def _clean(value):
    return (value or '').strip() if isinstance(value, str) else ''


def _consumes_list(value):
    if isinstance(value, (list, tuple)):
        items = [str(v).strip() for v in value]
    else:
        items = [v.strip() for v in _clean(value).split(',')]
    return [v for v in items if v]


def decide_record(intent, target=None, produces=None, consumes=None):
    """The record shape of a decision, before any ledger sees it."""
    intent = _clean(intent)
    if not intent:
        return {'ok': False, 'op': 'decision',
                'error': 'a decision needs an intent: what the next moves '
                         'are for and why, in your own words'}
    if len(intent) > 600:
        return {'ok': False, 'op': 'decision',
                'error': 'keep the intent to a sentence or two (under 600 '
                         'characters); scratch work belongs in tactic calls'}
    return {'ok': True, 'op': 'decision',
            'args': {'intent': intent, 'target': _clean(target),
                     'produces': _clean(produces),
                     'consumes': _consumes_list(consumes)}}


def agent_decide(context, values):
    """do! dispatcher handler: record the decision on the session ledger."""
    rec = decide_record(values.get('intent'), values.get('target'),
                        values.get('produces'), values.get('consumes'))
    if not rec['ok']:
        return rec
    try:
        step = context.decide(rec['args'])
    except ValueError as exc:
        return {'ok': False, 'op': 'decision', 'error': str(exc)}
    return {'ok': True, 'op': 'decision', 'id': step['id'],
            'args': step['args'],
            'coverage': 'proposed — no recorded step yet; the tactic '
                        'steps you run next are recorded under this '
                        'decision, and the notebook shows what they '
                        'established'}


def cli_decide(context, values):
    """CLI handler: record on the --session ledger when one is given."""
    rec = decide_record(values.get('intent'), values.get('target'),
                        values.get('produces'), values.get('consumes'))
    if not rec['ok']:
        return rec
    ledger = getattr(context, 'ledger', None) if context is not None else None
    if ledger is None:
        rec['hint'] = 'not recorded: pass --session to record the decision'
        return rec
    try:
        step = ledger.record_decision(rec['args'])
    except ValueError as exc:
        return {'ok': False, 'op': 'decision', 'error': str(exc)}
    ledger.save()
    rec['id'] = step['id']
    rec['step'] = {'id': step['id'], 'hash': step['hash']}
    return rec


# ---------------------------------------------------------------------------
# coverage

def _covers(expr, goal, establishes):
    import primitives
    try:
        if primitives.same_expression(expr, goal):
            return True
        return bool(primitives.covers_goal(expr, goal,
                                           establishes=establishes))
    except Exception:
        return False


def _links(prev_result, cur_input):
    from ledger import _chain_links
    try:
        return bool(prev_result) and bool(cur_input) and _chain_links(
            prev_result, cur_input)
    except Exception:
        return False


def coverage(ledger, run=None, spine=None, refusals=None, outcome=None,
             open_reason=None):
    """Coverage of every decision recorded in ``run`` (all runs when None).

    ``spine`` is the designated chain's step ids (the ledger's own
    presentation spine when not given); ``refusals`` maps decision id to
    the number of refused calls the session counted under it (run
    metadata, never ledger content); ``outcome`` is ``'result'``,
    ``'open'`` or None and decides the status of the last decision.
    """
    steps = ledger.steps
    decisions = [s for s in steps if s.get('op') == 'decision'
                 and (run is None or s.get('run') == run)]
    if not decisions:
        return []
    if spine is None:
        try:
            spine = ledger.presentation_topology()['spine']
        except Exception:
            spine = []
    spine = set(spine)
    spine_known = bool(spine)
    refusals = refusals or {}
    out = []
    for index, d in enumerate(decisions):
        did = d['id']
        args = d.get('args') or {}
        members = [s for s in steps if s.get('decision') == did
                   and s.get('op') != 'decision']
        transforming = [s for s in members if s.get('result') is not None]
        notes = [s['id'] for s in members if s.get('op') == 'comment']
        markers = [s['id'] for s in members if s.get('op') == 'branch']
        segments = []
        for s in transforming:
            if segments and _links(segments[-1]['last']['result'],
                                   s['input']):
                segments[-1]['last'] = s
                segments[-1]['ids'].append(s['id'])
            else:
                segments.append({'first': s, 'last': s, 'ids': [s['id']]})
        checks = Counter((s.get('check') or {}).get('status', '?')
                         for s in transforming)
        on_spine = [s['id'] for s in transforming if s['id'] in spine]
        target = args.get('target') or ''
        produces = args.get('produces') or ''
        target_covered = (any(_covers(s.get('input'), target, False)
                              for s in transforming)
                          if target else None)
        produces_covered = (any(_covers(s.get('result'), produces, False)
                                for s in transforming)
                            if produces else None)
        unchecked = any(st not in ('agree', 'exact') for st in checks)
        if not transforming:
            verdict = 'proposed'
            why = 'no recorded step establishes this'
        elif produces and not produces_covered:
            verdict = 'proposed'
            why = ('no recorded step reaches what it declares to '
                   'produce')
        elif unchecked:
            verdict = 'partly unchecked'
            why = ', '.join(f'{n} {st}' for st, n in checks.items()
                            if st not in ('agree', 'exact'))
        else:
            verdict = 'supported'
            why = ''
        if index + 1 < len(decisions):
            status, reason = 'closed', None
        elif outcome == 'open':
            status, reason = 'left open', open_reason
        elif outcome == 'result':
            status, reason = 'closed', None
        else:
            status, reason = 'current', None
        assumptions = []
        for s in transforming:
            for a in s.get('assumptions') or []:
                text = a.get('text') if isinstance(a, dict) else str(a)
                if text not in assumptions:
                    assumptions.append(text)
        out.append({
            'id': did, 'intent': args.get('intent', ''),
            'target': target, 'produces': produces,
            'consumes': list(args.get('consumes') or []),
            'goal': d.get('goal'), 'run': d.get('run'),
            'steps': [s['id'] for s in transforming],
            'notes': notes, 'markers': markers,
            'segments': [{'ids': g['ids'], 'from': g['first']['input'],
                          'to': g['last']['result']} for g in segments],
            'checks': dict(checks), 'on_spine': on_spine,
            'spine_known': spine_known,
            'target_covered': target_covered,
            'produces_covered': produces_covered,
            'assumptions': assumptions,
            'refused': int(refusals.get(did, 0)),
            'verdict': verdict, 'why': why,
            'status': status, 'reason': reason,
        })
    return out


def badge(entry):
    """One line of plain text saying what the ledger established under a
    decision — the same words in every renderer."""
    if entry['verdict'] == 'proposed':
        return f"proposed — {entry['why']}"
    ids = entry['steps']
    span = ids[0] + (f'–{ids[-1]}' if len(ids) > 1 else '')
    checks = ', '.join(f'{n} {st}' for st, n in entry['checks'].items())
    n, on = len(ids), len(entry['on_spine'])
    if not entry.get('spine_known', True):
        where = 'no designated chain yet'
    elif on == n:
        where = "on the answer's chain"
    elif on:
        where = f"{on} of {n} on the answer's chain"
    else:
        where = "none on the answer's chain"
    head = ('supported by' if entry['verdict'] == 'supported'
            else f"partly unchecked ({entry['why']}) —")
    return f'{head} {span} · {checks} · {where}'
