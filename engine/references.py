#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""References: a tactic argument that names a recorded result.

A reference is an ID, never a spelling. ``@s12`` is the result step ``s12``
recorded; ``@s12.rhs`` is the right side of that result; ``@goal`` is the
expression the run was asked about. The engine substitutes its OWN recorded
string, so the text a caller holds for a result is never read back, and the
step records where each such argument came from (``refs``, ``input_ref``).

Grammar (whitespace around the whole token is ignored)::

    reference := '@' base ('.' selector)*
    base      := 'goal' | 's' N
    selector  := 'lhs' | 'rhs' | 'row[' I ']' | 'piece[' I ']' | 'term[' I ']'

N is a step number (``s1``, ``s12``), I a 0-based index. Any other string
that starts with ``@`` is refused with the usage message below; it never
reaches the LaTeX parser.

The selectors are the engine's existing structural readers applied to the
recorded string, so they are part of the replay contract — a change to one
makes an old reference resolve differently, and replay fails, which is the
right failure:

==========  ==============================================================
``lhs/rhs`` ``ledger._relation_parts`` — a side of a relation
``row[i]``  ``ledger._structural_members`` — a row of a comma system of
            relations, or a conjunct of a ``\\land`` conjunction
``piece[i]`` ``ledger._recorded_parts`` — the pieces the step itself
            persisted (``terms`` of a linearity split); first selector only
``term[i]`` :func:`terms` — a top-level signed summand, refused unless the
            summands add back up to the whole
==========  ==============================================================

LANDMINE: never resolve a reference by text linking. ``_chain_links`` is
symmetric (a wrapper links its body and the body links the wrapper), so "the
step this text links to" swapped a limit for its body when it was tried.
Every lookup here is by step id.
"""
import re
from dataclasses import dataclass


USAGE = ('a reference is @goal or @s<N> (a recorded step id), optionally '
         'followed by selectors .lhs, .rhs, .row[i], .piece[i] or .term[i] '
         '(0-based), e.g. @s12, @s12.rhs, @s12.piece[0], @goal.lhs')

_STEP_ID = re.compile(r's[1-9][0-9]*\Z')
_TOKEN = re.compile(r'@(goal|s[1-9][0-9]*)((?:\.[A-Za-z_]+(?:\[[^\]]*\])?)*)\Z')
_SELECTOR = re.compile(r'\.(lhs|rhs|row|piece|term)(?:\[(0|[1-9][0-9]*)\])?')
_INDEXED = ('row', 'piece', 'term')


class RefusedReference(ValueError):
    """A reference that cannot be resolved; the message says why."""


def is_reference(value):
    """True for a string that claims to be a reference (starts with ``@``).

    Such a string is either resolved or refused; it is never handed to the
    LaTeX parser, which would reject ``@`` as an illegal character anyway.
    """
    return isinstance(value, str) and value.lstrip().startswith('@')


@dataclass(frozen=True)
class Reference:
    """One parsed reference: a base (``goal`` or a step id) and a path of
    selectors, each ``('lhs',)``, ``('rhs',)`` or ``(kind, index)``."""

    base: str
    path: tuple = ()

    @property
    def is_goal(self):
        return self.base == 'goal'

    @property
    def whole(self):
        """A whole reference names a result itself, not a part of it."""
        return not self.path

    def spelling(self):
        out = '@' + self.base
        for element in self.path:
            out += '.' + element[0]
            if len(element) > 1:
                out += f'[{element[1]}]'
        return out

    def entry(self, goal=None):
        """The JSON record a step keeps for this reference.

        A step reference keeps its id. The goal is not a ledger record, so
        a goal reference keeps the goal text itself: replay re-applies the
        path to it and compares with the recorded argument.
        """
        path = [list(element) for element in self.path]
        if self.is_goal:
            return {'goal': goal, 'path': path}
        return {'step': self.base, 'path': path}


def parse(text):
    """Parse a reference spelling, or refuse it with the usage message."""
    if not is_reference(text):
        raise RefusedReference(f'{text!r} is not a reference; {USAGE}')
    token = text.strip()
    match = _TOKEN.match(token)
    if match is None:
        raise RefusedReference(f'cannot read reference {token!r}; {USAGE}')
    base, tail = match.group(1), match.group(2)
    path = []
    position = 0
    while position < len(tail):
        selector = _SELECTOR.match(tail, position)
        if selector is None:
            raise RefusedReference(
                f'cannot read selector {tail[position:]!r} of {token!r}; '
                f'{USAGE}')
        kind, index = selector.group(1), selector.group(2)
        if kind in _INDEXED:
            if index is None:
                raise RefusedReference(
                    f'{kind} needs an index, e.g. .{kind}[0], in {token!r}; '
                    f'{USAGE}')
            path.append((kind, int(index)))
        else:
            if index is not None:
                raise RefusedReference(
                    f'{kind} takes no index, in {token!r}; {USAGE}')
            path.append((kind,))
        position = selector.end()
    return Reference(base, tuple(path))


def from_entry(entry):
    """The reference a recorded ``refs``/``input_ref`` entry names.

    Read back through the same grammar as a typed spelling, so a recorded
    entry can never name something a caller could not have written.
    Returns ``(reference, goal_text)``; ``goal_text`` is None for a step.
    """
    if not isinstance(entry, dict):
        raise RefusedReference('a recorded reference must be an object')
    path = entry.get('path')
    if not isinstance(path, list):
        raise RefusedReference('a recorded reference needs a path list')
    if set(entry) == {'step', 'path'}:
        base, goal = entry['step'], None
        if not isinstance(base, str) or not _STEP_ID.match(base):
            raise RefusedReference(f'malformed recorded step id {base!r}')
    elif set(entry) == {'goal', 'path'}:
        base, goal = 'goal', entry['goal']
        if not isinstance(goal, str) or not goal.strip():
            raise RefusedReference('a recorded goal reference needs the '
                                   'goal text')
    else:
        raise RefusedReference('a recorded reference names exactly one of '
                               'step or goal, plus its path')
    spelling = '@' + base
    for element in path:
        if (not isinstance(element, list) or not element
                or not isinstance(element[0], str)):
            raise RefusedReference(f'malformed selector {element!r}')
        if len(element) == 1:
            spelling += '.' + element[0]
        elif len(element) == 2 and type(element[1]) is int:
            spelling += f'.{element[0]}[{element[1]}]'
        else:
            raise RefusedReference(f'malformed selector {element!r}')
    reference = parse(spelling)
    if reference.entry(goal) != entry:
        raise RefusedReference(f'malformed recorded reference {entry!r}')
    return reference, goal


# ---------------------------------------------------------------------------
# lookup and selection
# ---------------------------------------------------------------------------

def _ledger():
    import ledger
    return ledger


def recorded_step(steps, step_id):
    """The transforming step ``step_id`` among ``steps``, or refuse.

    The scope is the one ``STEP`` arguments have always had: any
    transforming step of this session's (shared) ledger.
    """
    from tactic_registry import TRANSFORMING_OPS
    for step in steps:
        if step.get('id') == step_id:
            if (step.get('op') not in TRANSFORMING_OPS
                    or step.get('result') is None):
                raise RefusedReference(
                    f'{step_id} is a {step.get("op")!r} record, not a '
                    'transforming step; it has no result to reference')
            return step
    raise RefusedReference(
        f'unknown step {step_id!r}: a reference names a transforming step '
        'already recorded in this session\'s ledger')


def parts(text, kind, step=None):
    """Every part of one kind that ``text`` has, by the engine's readers.

    ``step`` is the step whose recorded result ``text`` is; only ``piece``
    reads it, because pieces are what the step persisted, not a reading of
    its result string.
    """
    import primitives
    ledger = _ledger()
    if kind in ('lhs', 'rhs'):
        try:
            sides = ledger._relation_parts(text)
        except primitives.PrimitiveError as exc:
            raise RefusedReference(f'cannot read {text!r}: {exc}')
        if sides is None:
            raise RefusedReference(
                f'{text!r} is not a relation; it has no {kind}')
        return [sides[0] if kind == 'lhs' else sides[1]]
    if kind == 'row':
        rows = ledger._structural_members(text)
        if not rows:
            raise RefusedReference(
                f'{text!r} is neither a comma system of relations nor a '
                '\\land conjunction; it has no rows')
        return rows
    if kind == 'piece':
        if step is None:
            raise RefusedReference(
                'piece[i] reads the pieces a step recorded, so it must be '
                'the first selector of a step reference (@s12.piece[0])')
        pieces = ledger._recorded_parts(step)
        if not pieces:
            raise RefusedReference(
                f'{step.get("id")} recorded no pieces; use term[i] for the '
                'summands of its result')
        return pieces
    if kind == 'term':
        return terms(text)
    raise RefusedReference(f'unknown selector {kind!r}; {USAGE}')


def select(text, path, step=None):
    """Apply a selector path to ``text`` (the result of ``step``)."""
    for element in path:
        kind = element[0]
        listed = parts(text, kind, step)
        index = element[1] if len(element) > 1 else 0
        if not 0 <= index < len(listed):
            raise RefusedReference(
                f'{kind}[{index}] is out of range: {text!r} has '
                f'{len(listed)} {kind}{"s" if len(listed) != 1 else ""}')
        text = listed[index]
        step = None                     # a part of a part reads text only
    return text


def resolve(reference, steps, goal=None):
    """The text a reference names: the recorded result (or the goal) with
    each selector applied in turn. ``steps`` is the ledger's step list."""
    if isinstance(reference, str):
        reference = parse(reference)
    if reference.is_goal:
        if not isinstance(goal, str) or not goal.strip():
            raise RefusedReference(
                '@goal names the expression a committed command asked '
                'about; this run has none')
        return select(goal, reference.path)
    step = recorded_step(steps, reference.base)
    return select(step['result'], reference.path, step)


def resolve_step_id(reference, steps):
    """For an argument that names a step (a ``STEP`` metavar): the id."""
    if isinstance(reference, str):
        reference = parse(reference)
    if reference.is_goal:
        raise RefusedReference(
            'this argument names a recorded step, and @goal is not one')
    if not reference.whole:
        raise RefusedReference(
            f'this argument names a recorded step; pass @{reference.base} '
            f'(or {reference.base}) without a selector')
    recorded_step(steps, reference.base)
    return reference.base


def cited_result(text, steps):
    """The step a ``set_result`` reference designates.

    Only a whole step reference designates: a selection names a whole
    recorded result, as it always has, and the goal is the question rather
    than anything established.
    """
    reference = parse(text)
    if reference.is_goal:
        raise RefusedReference(
            '@goal is the requested expression, not an established result; '
            'designate the step that answers it')
    if not reference.whole:
        raise RefusedReference(
            f'set_result designates a whole recorded result; '
            f'{reference.spelling()} is a part of one — establish that part '
            'with a step and designate the step')
    return recorded_step(steps, reference.base)


# ---------------------------------------------------------------------------
# the one new reader
# ---------------------------------------------------------------------------

def terms(latex):
    """Top-level signed summands of ``latex``, GUARDED: they must add back
    up to the whole, or the selection is refused.

    Brackets that only group are looked through (as ``integrate_linearity``
    does); semantic brackets (``|...|``, floor, ceiling) are an object. A
    non-sum is its own single term. A relation has sides, not terms.

    The guard is what makes this reader safe to cite: a summand spelled so
    that it reads differently on its own (a function argument capturing
    differently, a lost sign) changes what the summands add up to, and
    that is refused rather than handed on.
    """
    import primitives
    from notation import Notation
    try:
        sym, notation = primitives.parse_latex(latex, allow_derivative=True)
    except primitives.PrimitiveError as exc:
        raise RefusedReference(f'cannot read {latex!r}: {exc}')
    while True:
        group = notation.vgetf(sym, [Notation.GROUP, Notation.V_GROUP,
                                     Notation.S_GROUP])
        if group is None or Notation.is_semantic_bracket(group):
            break
        sym = group.args[0]
    if notation.getf(sym, Notation.COMP) is not None:
        raise RefusedReference(
            f'{latex!r} is a relation; it has sides, not terms — select '
            '.lhs or .rhs first')
    listed = notation.getf(sym, Notation.S_LIST)
    if listed is None:
        return [latex]
    out = []
    for term in listed.args:
        sign = notation.vgetf(term, [Notation.PLUS, Notation.MINUS])
        if sign is None:
            out.append(primitives.write_latex(term, notation))
            continue
        body = primitives.write_latex(sign.args[0], notation)
        if sign.sym == Notation.MINUS:
            if primitives._is_sum_str(body) or body.lstrip().startswith('-'):
                body = primitives._paren(body)
            body = '-' + body
        out.append(body)
    joined = ' + '.join(f'\\left({t}\\right)' for t in out)
    if not _adds_up(latex, joined):
        raise RefusedReference(
            f'the top-level terms of {latex!r} could not be read so that '
            'they add back up to it; select a different part')
    return out


def _adds_up(whole, joined):
    import primitives
    from tactics import core
    try:
        if primitives.same_expression(whole, joined):
            return True
    except Exception:
        pass
    try:
        verdict = core.equal_exprs(whole, joined)
    except Exception:
        return False
    return bool(verdict.get('ok') and verdict.get('verdict') == 'yes')


# ---------------------------------------------------------------------------
# what a step records, and how admission and replay re-check it
# ---------------------------------------------------------------------------

def annotate(result, refs, order):
    """Attach ``refs`` and ``input_ref`` to a tactic's successful record.

    ``refs`` maps argument name -> recorded entry; ``order`` is the
    argument names in the tactic's own order. ``input_ref`` is the entry of
    the first referenced argument whose resolved text IS the step's
    reported ``input`` — string identity, decided here, never a linking
    comparison. Only that argument decides it: a reference on any other
    argument says nothing about where the step's input came from.
    """
    if not refs:
        return result
    out = dict(result)
    out['refs'] = {name: refs[name][0] for name in order if name in refs}
    current = result.get('input')
    for name in order:
        if name in refs and current is not None and refs[name][1] == current:
            out['input_ref'] = refs[name][0]
            break
    return out


def verify(step, earlier):
    """Why ``step``'s references do not re-resolve, or None.

    Each ``refs`` entry is resolved again against ``earlier`` (the steps
    recorded before this one) and must give exactly the argument text the
    step recorded — the text replay re-runs the tactic with. ``input_ref``
    must be one of those entries and name the step's own ``input``. So an
    entry edited to name another step, and argument text edited under an
    intact entry, both fail.
    """
    refs = step.get('refs')
    input_ref = step.get('input_ref')
    if refs is None and input_ref is None:
        return None
    if not isinstance(refs, dict) or not refs:
        return 'input_ref without refs' if refs is None \
            else 'refs must be a non-empty object'
    args = step.get('args') or {}
    for name, entry in refs.items():
        if name not in args:
            return f'reference for {name!r} names no recorded argument'
        try:
            reference, goal = from_entry(entry)
            text = resolve(reference, earlier, goal=goal)
        except RefusedReference as exc:
            return f'{name}: {exc}'
        if text != args[name]:
            return (f'recorded argument {name!r} is not the text '
                    f'{reference.spelling()} resolves to')
    if input_ref is not None:
        named = [name for name, entry in refs.items() if entry == input_ref]
        if not named:
            return 'input_ref is not one of the step\'s references'
        if not any(args.get(name) == step.get('input') for name in named):
            return 'input_ref does not name the step input'
    return None
