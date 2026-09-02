#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Indefinite-integration tactics."""
import math
from fractions import Fraction

from notation import Notation, Symbol
from value import Value, IntegerValue, FracValue
from polyrat import (Poly, NotInFragment, to_ratfunc, poly_to_notation,
                     FUNCTION_NAMES as FUNC_NAMES)

from primitives import (
    FRAC_NAMES, PrimitiveError, parse_latex, write_latex, free_symbols,
    _result, _error, _peel_groups, _strip_integral, _paren, _is_sum_str,
    definite_integral_parts, numeric_definite_check,
    same_expression, _infinity_sign, _limit_latex, _int_literal,
    _plain_symbol_name, numeric_improper_check,
    _relation_parts, _IntegralPlaceholderer, numeric_reduction_check,
    numeric_known_integral_check,
)
from tactics.core import (
    equal_exprs, substitute, _merge_checks, _assumption_records,
)
from tactics.differentiation import (
    _d_mul, _d_add, _d_neg, differentiate, _derivative_check,
)

# ---------------------------------------------------------------------------
# integration tactics (no autonomous `integrate` on purpose: the agent picks
# the tactic, toymath mechanically completes it)
# ---------------------------------------------------------------------------

_ANTIDERIV_TABLE = {
    '\\sin': lambda x: f'-\\cos\\left({x}\\right)',
    '\\cos': lambda x: f'\\sin\\left({x}\\right)',
    '\\exp': lambda x: f'\\exp\\left({x}\\right)',
    '\\sinh': lambda x: f'\\cosh\\left({x}\\right)',
    '\\cosh': lambda x: f'\\sinh\\left({x}\\right)',
}



def _integrand(expr, var):
    """Parse expr, stripping an optional \\int ... d<var> wrapper.
    Returns (sym, notation, integrand_latex)."""
    sym, notation = parse_latex(expr)
    inner = _strip_integral(sym, notation, var)
    if inner is not None:
        sym = inner
    return sym, notation, write_latex(sym, notation)


def _fresh_constant(taken):
    for name in ('C', 'K', 'Q'):
        if name not in taken:
            return name
    return 'C'


def _power_integrate_ratfunc(rf, var, assumptions, allow_log):
    """Antiderivative latex (no constant) for num/den where den is a
    constant or a single monomial in var. Raises PrimitiveError."""
    den = rf.den
    if den.variables() - {var}:
        raise PrimitiveError(
            'denominator must be constant or a power of the variable')
    if den.is_const():
        m, dconst = 0, den.const_value()
    else:
        if len(den.terms) != 1:
            raise PrimitiveError(
                'denominator must be a single power of the variable')
        (mono, dconst), = den.terms.items()
        m = dict(mono).get(var, 0)
    pos = {}
    neg_parts = []
    log_parts = []
    for mono, coeff in rf.num.terms.items():
        d = dict(mono)
        k = d.pop(var, 0)
        rest = tuple(sorted(d.items()))
        e = k - m
        if e == -1:
            if not allow_log:
                raise PrimitiveError(
                    'a term integrates to a logarithm (exponent -1); '
                    'use integrate_table for it')
            log_parts.append((coeff / dconst, rest))
            continue
        c2 = coeff / dconst / (e + 1)
        if e + 1 > 0:
            nm = tuple(sorted(list(rest) + [(var, e + 1)]))
            pos[nm] = pos.get(nm, Fraction(0)) + c2
        else:
            neg_parts.append((c2, rest, -(e + 1)))
    parts = []
    p = Poly(pos)
    if not p.is_zero():
        out_n = Notation()
        parts.append(write_latex(poly_to_notation(p, out_n), out_n))
    for c2, rest, pw in sorted(neg_parts, key=lambda t: (t[2], t[1])):
        out_n = Notation()
        num_s = write_latex(poly_to_notation(Poly({rest: abs(c2)}), out_n),
                            out_n)
        den_s = var if pw == 1 else f'{var}^{{{pw}}}'
        frac = f'\\frac{{{num_s}}}{{{den_s}}}'
        parts.append('-' + frac if c2 < 0 else frac)
    for c2, rest in sorted(log_parts, key=lambda t: t[1]):
        out_n = Notation()
        coeff_s = write_latex(poly_to_notation(Poly({rest: abs(c2)}), out_n),
                              out_n)
        term = _d_mul(coeff_s, f'\\ln\\left({var}\\right)')
        parts.append('-' + term if c2 < 0 else term)
        guard = {'text': f'{var} > 0', 'nonzero': var}
        if guard not in assumptions:
            assumptions.append(guard)
    if not parts:
        return '0'
    return _d_add(*parts)


def _is_bare_var(sym, notation, var):
    while True:
        g = notation.vgetf(sym, [Notation.GROUP, Notation.V_GROUP])
        if g is not None:
            sym = g.args[0]
            continue
        break
    return isinstance(sym, Symbol) and notation.get(sym) is None \
        and sym.name == var


def _sqrt_frac_latex(q):
    """LaTeX for \\sqrt{q}, q a positive Fraction, taking perfect-square
    numerator/denominator components exactly (\\sqrt{9/5} -> 3/\\sqrt{5})."""
    rn, rd = math.isqrt(q.numerator), math.isqrt(q.denominator)
    num_s = str(rn) if rn * rn == q.numerator \
        else f'\\sqrt{{{q.numerator}}}'
    den_s = str(rd) if rd * rd == q.denominator \
        else f'\\sqrt{{{q.denominator}}}'
    if den_s == '1':
        return num_s
    return f'\\frac{{{num_s}}}{{{den_s}}}'


def _arctan_integrate_ratfunc(rf, var):
    """Antiderivative latex (no constant) for c/(a var^2 + b) with rational
    literals a, b > 0 — the completed-square table family
    \\int dx/(x^2 + 1) = \\arctan x closed under positive scaling:
    \\int c/(a x^2 + b) dx = (c/\\sqrt{ab}) \\arctan(x \\sqrt{a/b}).
    Returns None when the ratfunc is not this shape."""
    if not rf.num.is_const():
        return None
    den = rf.den
    if den.variables() - {var}:
        return None
    terms = dict(den.terms)
    a = terms.pop(((var, 2),), None)
    b = terms.pop((), None)
    if a is None or b is None or terms or a <= 0 or b <= 0:
        return None
    c = rf.num.const_value()
    if c == 0:
        return '0'
    arg_s = _sqrt_frac_latex(a / b)
    arg = var if arg_s == '1' else _d_mul(arg_s, var)
    inner = f'\\arctan\\left({arg}\\right)'
    coeff_s = _sqrt_frac_latex(c * c / (a * b))
    term = inner if coeff_s == '1' else _d_mul(coeff_s, inner)
    return _d_neg(term) if c < 0 else term


def _steer_completed_square(rf, var):
    """A quadratic denominator with a linear term is one completing-the-
    square rewrite away from the arctan family — say so instead of the
    generic monomial-denominator refusal."""
    den = rf.den
    if den.variables() != {var}:
        return
    degs = {dict(mono).get(var, 0) for mono in den.terms}
    if max(degs, default=0) == 2 and 1 in degs:
        raise PrimitiveError(
            'quadratic denominator with a linear term: complete the square '
            'with integrate_rewrite to 1/(a (x+d)^2 + e), substitute the '
            'shifted variable, then integrate_table closes 1/(a u^2 + b)')


def _table_integrate(sym, notation, var, assumptions):
    """Mechanical antiderivative (no constant): power rule + logarithm +
    arctan family + basic functions of the bare variable, closed under sums
    and constant factors — symbolic var-free factors included (fully
    constant integrands integrate to c·var).
    Raises PrimitiveError with an honest reason otherwise."""
    rf = None
    try:
        rf = to_ratfunc(sym, notation)
    except NotInFragment:
        pass
    except ZeroDivisionError:
        raise PrimitiveError('integrand contains division by zero')
    rational_error = None
    if rf is not None:
        try:
            return _power_integrate_ratfunc(rf, var, assumptions,
                                            allow_log=True)
        except PrimitiveError as e:
            alt = _arctan_integrate_ratfunc(rf, var)
            if alt is not None:
                return alt
            # Do NOT raise yet: the structural branches below can peel
            # var-free SYMBOLIC factors the rational legs refuse
            # (1/(ab(v^2+1)) is multivariate to polyrat but one constant
            # split away from the arctan rule — live: the
            # a^2 sin^2 + b^2 cos^2 arctangent cell). If they cannot
            # close it either, the rational refusal below is the honest
            # message, with the completed-square steering preserved.
            rational_error = e
    try:
        return _table_structural(sym, notation, var, assumptions)
    except PrimitiveError:
        if rational_error is not None:
            _steer_completed_square(rf, var)
            raise rational_error
        raise


def _is_func_head_factor(a, notation):
    """A product factor that is a function HEAD — bare (`\\cosh`) or
    powered (`\\cosh^{2}`, an INDEX whose base is a function name).
    Under the application reading convention such a factor BINDS what
    follows it, so a constant-peel that treats it as a var-free factor
    reads `\\frac{1}{\\cosh^{2} x}` as `\\frac{1}{\\cosh^{2}} \\cdot
    \\frac{1}{x}` — a live run recorded exactly that false
    antiderivative with a skipped check."""
    if (isinstance(a, Symbol) and notation.get(a) is None
            and a.name in FUNC_NAMES):
        return True
    idx = notation.getf(a, Notation.INDEX)
    if idx is None:
        return False
    base = idx.args[0]
    return (isinstance(base, Symbol) and notation.get(base) is None
            and base.name in FUNC_NAMES)


def _table_structural(sym, notation, var, assumptions):
    """The spelling-structural half of the table: unwraps groups and
    signs, splits sums, peels var-free (possibly symbolic) constant
    factors from products and denominators, and applies the basic
    function/power rules. Sub-terms re-enter `_table_integrate`, so a
    peeled core gets the rational legs again."""
    if var not in free_symbols(sym, notation):
        # var-free integrand outside the rational fragment (\sqrt{5}/5,
        # 1+\sqrt{2}, ...): a constant integrates to c·var regardless of
        # its spelling
        c = write_latex(sym, notation)
        return _d_mul(_paren(c) if _is_sum_str(c) else c, var)
    if not isinstance(sym, Symbol):
        raise PrimitiveError(f'cannot integrate term {sym!r}')
    f = notation.get(sym)
    if f is None:
        raise PrimitiveError(f'no rule to integrate {sym.name}')
    op = f.sym
    if op in (Notation.GROUP, Notation.V_GROUP, Notation.S_GROUP,
              Notation.PLUS):
        return _table_integrate(f.args[0], notation, var, assumptions)
    if op == Notation.MINUS:
        return _d_neg(_table_integrate(f.args[0], notation, var,
                                       assumptions))
    if op == Notation.S_LIST:
        parts = []
        for t in f.args:
            sign = notation.vgetf(t, [Notation.PLUS, Notation.MINUS])
            if sign is not None and sign.sym == Notation.MINUS:
                parts.append(_d_neg(_table_integrate(
                    sign.args[0], notation, var, assumptions)))
            elif sign is not None:
                parts.append(_table_integrate(sign.args[0], notation, var,
                                              assumptions))
            else:
                parts.append(_table_integrate(t, notation, var, assumptions))
        return _d_add(*parts)
    if op == Notation.P_LIST:
        # peel var-free constant factors off the front
        args = [a for a in f.args if not (isinstance(a, Symbol)
                                          and a.name in Notation.styles)]
        consts = []
        i = 0
        while i < len(args):
            a = args[i]
            if _is_func_head_factor(a, notation):
                break
            if var in free_symbols(a, notation):
                break
            consts.append(write_latex(a, notation))
            i += 1
        core = args[i:]
        if not core:
            # fully constant integrand: c dx -> c x
            return _d_mul(_d_mul(*consts) if consts else '1', var)
        if len(core) == 1:
            inner = _table_integrate(core[0], notation, var, assumptions)
        else:
            inner = _table_core_plist(core, notation, var)
        if consts:
            return _d_mul(*(consts + [_paren(inner) if _is_sum_str(inner)
                                      else inner]))
        return inner
    if op == Notation.SLASH or op.name in FRAC_NAMES:
        num, den = f.args[0], f.args[1]
        if var in free_symbols(den, notation):
            if var in free_symbols(num, notation):
                raise PrimitiveError(
                    'no table rule for a variable denominator beyond 1/x; '
                    'use integrate_power_rule or substitution')
            # var-free numerator over a variable denominator: c/g = c*(1/g).
            # Split var-free factors out of a product denominator, then the
            # reciprocal of the variable core re-enters the rational path
            # (arctan family included). Termination: the rebuilt reciprocal
            # has a literal-1 numerator and an unsplittable denominator, so
            # every recursion strictly simplifies the fraction.
            num_q = _rational_literal(num, notation)
            num_s = _frac_latex(num_q) if num_q is not None and num_q > 0 \
                else write_latex(_peel_groups(num, notation), notation)
            dcore = _peel_groups(den, notation)
            df = notation.getf(dcore, Notation.P_LIST)
            dconsts, dvars = [], []
            if df is not None and not any(
                    _is_func_head_factor(a, notation) for a in df.args):
                for a in df.args:
                    if isinstance(a, Symbol) and a.name in Notation.styles:
                        continue
                    (dconsts if var not in free_symbols(a, notation)
                     else dvars).append(a)
            if dconsts and len(dvars) == 1:
                recip_sym, recip_n = parse_latex(
                    f'\\frac{{1}}{{{write_latex(dvars[0], notation)}}}')
                inner = _table_integrate(recip_sym, recip_n, var,
                                         assumptions)
                const_s = _d_mul(*[write_latex(a, notation)
                                   for a in dconsts])
                coeff = f'\\frac{{{num_s}}}{{{const_s}}}'
                return _d_mul(coeff,
                              _paren(inner) if _is_sum_str(inner) else inner)
            if num_q != 1:
                recip_sym, recip_n = parse_latex(
                    f'\\frac{{1}}{{{write_latex(den, notation)}}}')
                inner = _table_integrate(recip_sym, recip_n, var,
                                         assumptions)
                return _d_mul(
                    _paren(num_s) if _is_sum_str(num_s) else num_s,
                    _paren(inner) if _is_sum_str(inner) else inner)
            raise PrimitiveError(
                'no table rule for a variable denominator beyond 1/x; '
                'use integrate_power_rule or substitution')
        den_s = write_latex(den, notation)
        inner = _table_integrate(num, notation, var, assumptions)
        return f'\\frac{{{inner}}}{{{den_s}}}'
    if op == Notation.INDEX:
        sub, sup_l, power, sup_r = f.args[1]
        base = f.args[0]
        if (isinstance(base, Symbol) and base.name == 'e'
                and power is not None and sub is None and sup_l is None
                and sup_r is None and _is_bare_var(power, notation, var)):
            return f'e^{{{var}}}'
        raise PrimitiveError(
            'no table rule for this power; integrate_power_rule handles '
            'rational literal exponents, or use integrate_by_parts')
    if op == Notation.FUNC:
        fname, arg = f.args[0], f.args[1]
        if isinstance(fname, Symbol) and fname.name in _ANTIDERIV_TABLE \
                and _is_bare_var(arg, notation, var):
            return _ANTIDERIV_TABLE[fname.name](var)
        raise PrimitiveError(
            'table rules require a basic function of the bare variable')
    raise PrimitiveError(f'no rule to integrate operation {op.name}')


def _table_core_plist(core, notation, var):
    """Integrate a p-list core of the form [func, arg...] where the
    argument is the bare variable."""
    head = core[0]
    if (isinstance(head, Symbol) and notation.get(head) is None
            and head.name in _ANTIDERIV_TABLE):
        rest = core[1:]
        if len(rest) == 1 and _is_bare_var(rest[0], notation, var):
            return _ANTIDERIV_TABLE[head.name](var)
        raise PrimitiveError(
            f'{head.name}: table rules require the bare variable as '
            'argument; use integrate_by_parts or substitution')
    raise PrimitiveError(
        'integrand is a product; use integrate_by_parts and choose u, dv')


def _finish_integration(op, args, expr, integrand_latex, body, var,
                        assumptions):
    taken = set()
    try:
        s, n = parse_latex(integrand_latex)
        taken = free_symbols(s, n) | {var}
    except PrimitiveError:
        pass
    const = _fresh_constant(taken)
    result = f'{body} + {const}'
    try:
        parse_latex(result)
    except PrimitiveError as e:
        return _error(op, args, f'internal: unparseable result: {e}')
    rec = _result(op, args, expr, result, assumptions=assumptions,
                  extra={'constant': const, 'integrand': integrand_latex})
    rec['check'] = _derivative_check(result, integrand_latex, var)
    return rec


def _rational_literal(sym, notation):
    """Fraction value of a rational-literal subtree (IntegerValue,
    FracValue, \\frac/SLASH of literals, +/-/group wrappers); None when
    the subtree is not an exact rational literal."""
    sign = 1
    guard = 0
    while guard < 64:
        guard += 1
        if isinstance(sym, IntegerValue):
            return Fraction(sign * sym.val)
        if isinstance(sym, FracValue):
            if sym.denom == 0:
                return None
            return Fraction(sign * sym.num, sym.denom)
        if not isinstance(sym, Symbol):
            return None
        f = notation.get(sym)
        if f is None:
            return None
        if f.sym == Notation.MINUS:
            sign, sym = -sign, f.args[0]
            continue
        if f.sym == Notation.PLUS:
            sym = f.args[0]
            continue
        if f.sym in (Notation.GROUP, Notation.V_GROUP):
            if Notation.is_semantic_bracket(f):
                return None
            sym = f.args[0]
            continue
        if f.sym == Notation.SLASH or f.sym.name in FRAC_NAMES:
            a = _rational_literal(f.args[0], notation)
            b = _rational_literal(f.args[1], notation)
            if a is None or b is None or b == 0:
                return None
            return sign * a / b
        return None
    return None


_MONOMIAL_MSG = ('integrate_power_rule integrates terms of the form '
                 'c x^{r} with rational literal c and r; for roots of the '
                 'variable inside a fraction substitute u = x^{1/n} via '
                 'integrate_substitute, otherwise use integrate_table or '
                 'integrate_by_parts')


def _monomial_parts(sym, notation, var):
    """(coeff, exponent) Fractions for a rational-literal monomial
    ``c * var^r``; raises PrimitiveError for anything else."""
    lit = _rational_literal(sym, notation)
    if lit is not None:
        return lit, Fraction(0)
    if isinstance(sym, Symbol):
        f = notation.get(sym)
        if f is None:
            if sym.name == var:
                return Fraction(1), Fraction(1)
            raise PrimitiveError(_MONOMIAL_MSG)
        if f.sym == Notation.MINUS:
            c, r = _monomial_parts(f.args[0], notation, var)
            return -c, r
        if f.sym == Notation.PLUS:
            return _monomial_parts(f.args[0], notation, var)
        if f.sym in (Notation.GROUP, Notation.V_GROUP) \
                and not Notation.is_semantic_bracket(f):
            return _monomial_parts(f.args[0], notation, var)
        if f.sym == Notation.INDEX:
            sub, sup_l, power, sup_r = f.args[1]
            base = _peel_groups(f.args[0], notation)
            if (sub is None and sup_l is None and sup_r is None
                    and power is not None and isinstance(base, Symbol)
                    and notation.get(base) is None and base.name == var):
                r = _rational_literal(power, notation)
                if r is None:
                    raise PrimitiveError(_MONOMIAL_MSG)
                return Fraction(1), r
            raise PrimitiveError(_MONOMIAL_MSG)
        if f.sym == Notation.SLASH or f.sym.name in FRAC_NAMES:
            cn, rn = _monomial_parts(f.args[0], notation, var)
            cd, rd = _monomial_parts(f.args[1], notation, var)
            if cd == 0:
                raise PrimitiveError('division by zero')
            return cn / cd, rn - rd
        if f.sym == Notation.P_LIST:
            c, r = Fraction(1), Fraction(0)
            for a in f.args:
                if isinstance(a, Symbol) and notation.get(a) is None \
                        and a.name in Notation.styles:
                    continue
                ca, ra = _monomial_parts(a, notation, var)
                c, r = c * ca, r + ra
            return c, r
    raise PrimitiveError(_MONOMIAL_MSG)


def _frac_latex(q):
    """Non-negative Fraction as a LaTeX literal."""
    if q.denominator == 1:
        return str(q.numerator)
    return f'\\frac{{{q.numerator}}}{{{q.denominator}}}'


def _rational_power_integrate(sym, notation, var, assumptions):
    """Antiderivative latex (no constant) for a sum of rational-literal
    monomials with at least one non-integer exponent. Records var > 0
    (fractional powers live on the positive axis). Raises PrimitiveError
    when a term is not such a monomial or integrates to a logarithm."""
    inner = _peel_groups(sym, notation)
    f = notation.getf(inner, Notation.S_LIST)
    terms = list(f.args) if f is not None else [inner]
    monos = []
    fractional = False
    for t in terms:
        c, r = _monomial_parts(t, notation, var)
        if r == -1:
            raise PrimitiveError(
                'a term integrates to a logarithm (exponent -1); '
                'use integrate_table for it')
        if r.denominator != 1:
            fractional = True
        if c != 0:
            monos.append((c / (r + 1), r + 1))
    if not fractional:
        raise PrimitiveError(_MONOMIAL_MSG)
    parts = []
    for c2, e in monos:
        neg = c2 < 0
        mag = -c2 if neg else c2
        if e > 0:
            pw = var if e == 1 else f'{var}^{{{_frac_latex(e)}}}'
            term = pw if mag == 1 else f'{_frac_latex(mag)}{pw}'
        else:
            pe = -e
            pw = var if pe == 1 else f'{var}^{{{_frac_latex(pe)}}}'
            term = f'\\frac{{{_frac_latex(mag)}}}{{{pw}}}'
        parts.append(('-' if neg else '+', term))
    if not parts:
        return '0'
    out = ('-' if parts[0][0] == '-' else '') + parts[0][1]
    for s, t in parts[1:]:
        out += f' {s} {t}'
    assumptions.append({'text': f'{var} > 0', 'nonzero': var})
    return out


def _symbolic_power_integrate(sym, notation, var, assumptions):
    """Antiderivative latex (no constant) for one monomial whose
    exponent is a VAR-FREE SYMBOLIC expression: ``x^{p}`` or
    ``\\frac{1}{x^{p}}`` with ``p`` free of the integration variable.
    Records ``p \\ne -1`` (the logarithm case) as a sampling
    constraint and ``var > 0`` (symbolic powers live on the positive
    axis, like fractional literals). Raises PrimitiveError for any
    other shape — sums, coefficients, and literal exponents belong to
    the existing branches."""
    inner = _peel_groups(sym, notation)
    reciprocal = False
    f = notation.get(inner)
    if f is not None and (f.sym == Notation.SLASH
                          or f.sym.name in FRAC_NAMES):
        if _int_literal(f.args[0], notation) != 1:
            raise PrimitiveError(
                'symbolic power rule takes a bare x^p or 1/x^p')
        reciprocal = True
        inner = _peel_groups(f.args[1], notation)
    idx = notation.getf(inner, Notation.INDEX)
    if idx is None:
        raise PrimitiveError('not a symbolic power of the variable')
    sub, sup_l, power, sup_r = idx.args[1]
    if (power is None or sub is not None or sup_l is not None
            or sup_r is not None
            or not _is_bare_var(idx.args[0], notation, var)):
        raise PrimitiveError('not a symbolic power of the variable')
    if isinstance(power, Symbol):
        exponent_free = free_symbols(power, notation)
    else:
        exponent_free = set()
    if not exponent_free:
        raise PrimitiveError(
            'the exponent is literal; the rational branches own it')
    if var in exponent_free:
        raise PrimitiveError(
            f'the exponent depends on {var!r}; no power rule applies')
    p_latex = write_latex(_peel_groups(power, notation), notation)
    if reciprocal:
        p_latex = f'-({p_latex})' if ('+' in p_latex or '-' in p_latex) \
            else f'-{p_latex}'
    up = f'({p_latex})+1' if ('+' in p_latex or '-' in p_latex) \
        else f'{p_latex}+1'
    assumptions.append({
        'text': f'{p_latex} \\ne -1 (the exponent -1 integrates to a '
                'logarithm)',
        'display': f'${p_latex} \\ne -1$ (exponent $-1$ is the '
                   'logarithm case)',
        'constraint': f'{p_latex} \\ne -1'})
    assumptions.append({'text': f'{var} > 0', 'nonzero': var})
    return f'\\frac{{{var}^{{{up}}}}}{{{up}}}'


def integrate_power_rule(expr, var):
    """Term-by-term power rule for polynomials and rational expressions
    with a constant or single-power denominator, plus rational-literal
    exponents (``x^{1/2}``; records var > 0) and var-free SYMBOLIC
    exponents (``x^{-n}``; records the exponent != -1 and var > 0).
    Refuses the literal exponent -1 case (that is integrate_table's
    logarithm rule)."""
    args = {'expr': expr, 'var': var}
    try:
        sym, notation, integrand_latex = _integrand(expr, var)
        rf = to_ratfunc(sym, notation)
    except PrimitiveError as e:
        return _error('integrate_power_rule', args, str(e))
    except ZeroDivisionError:
        return _error('integrate_power_rule', args, 'division by zero')
    except NotInFragment as e:
        assumptions = []
        try:
            body = _symbolic_power_integrate(sym, notation, var,
                                             assumptions)
            return _finish_integration('integrate_power_rule', args, expr,
                                       integrand_latex, body, var,
                                       assumptions)
        except PrimitiveError:
            pass
        if 'non-integer exponent' in str(e):
            # rational-literal exponents: direct power rule with var > 0
            assumptions = []
            try:
                body = _rational_power_integrate(sym, notation, var,
                                                 assumptions)
            except PrimitiveError as e2:
                return _error('integrate_power_rule', args,
                              f'outside the rational fragment: {e}; {e2}')
            return _finish_integration('integrate_power_rule', args, expr,
                                       integrand_latex, body, var,
                                       assumptions)
        return _error('integrate_power_rule', args,
                      f'outside the rational fragment: {e}; '
                      'use integrate_table or integrate_by_parts')
    assumptions = []
    try:
        body = _power_integrate_ratfunc(rf, var, assumptions,
                                        allow_log=False)
    except PrimitiveError as e:
        return _error('integrate_power_rule', args, str(e))
    return _finish_integration('integrate_power_rule', args, expr,
                               integrand_latex, body, var, assumptions)


def integrate_table(expr, var):
    """Basic-function antiderivatives (sin, cos, e^x, sinh, cosh, 1/x),
    closed under sums, constant factors, and the power rule."""
    args = {'expr': expr, 'var': var}
    try:
        sym, notation, integrand_latex = _integrand(expr, var)
        assumptions = []
        body = _table_integrate(sym, notation, var, assumptions)
    except PrimitiveError as e:
        return _error('integrate_table', args, str(e))
    return _finish_integration('integrate_table', args, expr,
                               integrand_latex, body, var, assumptions)


def _by_parts_pieces(expr, var, u, dv):
    """The mechanical content of one indefinite by-parts split.

    Shared by ``integrate_by_parts``, by the fold that closes it, and by
    that fold's replay validator, so no consumer has to trust — or
    re-spell — a recorded ``u v`` / remaining-integral string.  Returns a
    dict of pieces, or a plain string naming why the split is unavailable
    (the caller wraps it in its own op's error record)."""
    try:
        sym, notation, integrand_latex = _integrand(expr, var)
        usym, unotation = parse_latex(u)
        dvsym, dvnotation = parse_latex(dv)
    except PrimitiveError as e:
        return str(e)
    if var not in free_symbols(usym, unotation):
        return f'u must depend on {var!r}'
    eq = equal_exprs(f'{_paren(u)} {_paren(dv)}', integrand_latex)
    if not (eq.get('ok') and eq.get('verdict') == 'yes'):
        return (f'u * dv must equal the integrand '
                f'(verdict: {eq.get("verdict", "error")})')
    du_rec = differentiate(u, var)
    if not du_rec.get('ok'):
        return f'cannot differentiate u: {du_rec.get("error")}'
    assumptions = []
    try:
        v = _table_integrate(dvsym, dvnotation, var, assumptions)
    except PrimitiveError as e:
        try:
            # a var-free symbolic exponent (dv = x^{-n}) has its own
            # power rule; the derivative check below verifies v either way
            v = _symbolic_power_integrate(dvsym, dvnotation, var,
                                          assumptions)
        except PrimitiveError:
            return (f'cannot integrate dv mechanically: {e}; '
                    'choose a simpler dv')
    du = du_rec['result']
    uv = _d_mul(_paren(u) if _is_sum_str(u) else u,
                _paren(v) if _is_sum_str(v) or v.startswith('-') else v)
    inner = _d_mul(_paren(v) if _is_sum_str(v) or v.startswith('-') else v,
                   _paren(du) if _is_sum_str(du) or du.startswith('-')
                   else du)
    return {'integrand': integrand_latex,
            'dv_integrand': write_latex(dvsym, dvnotation),
            'u': u, 'dv': dv, 'v': v, 'du': du, 'uv': uv,
            'remaining': f'\\int {inner} \\, d {var}',
            'assumptions': assumptions, 'du_rec': du_rec}


def integrate_by_parts(expr, var, u, dv):
    """One application of integration by parts with the agent's choice of
    u and dv: returns u v - \\int v du. Requires u * dv == integrand; the
    remaining integral is left for the next step."""
    args = {'expr': expr, 'var': var, 'u': u, 'dv': dv}
    pieces = _by_parts_pieces(expr, var, u, dv)
    if isinstance(pieces, str):
        return _error('integrate_by_parts', args, pieces)
    result = f'{pieces["uv"]} - {pieces["remaining"]}'
    try:
        parse_latex(result)
    except PrimitiveError as e:
        return _error('integrate_by_parts', args,
                      f'internal: unparseable result: {e}')
    rec = _result('integrate_by_parts', args, expr, result,
                  assumptions=pieces['assumptions'],
                  extra={'u': u, 'du': pieces['du'], 'v': pieces['v'],
                         'dv': dv,
                         'remaining_integral': pieces['remaining']})
    # the whole result contains an unevaluated integral, so verify the
    # pieces: v' == dv (central differences) and du (already self-checked);
    # the by-parts identity itself is mechanical
    v_check = _derivative_check(pieces['v'], pieces['dv_integrand'], var)
    rec['check'] = _merge_checks(
        v_check, pieces['du_rec'].get('check', {'status': 'skipped'}))
    if rec['check'].get('status') == 'agree':
        rec['check']['method'] = 'per-piece (v and du verified)'
    return rec


def _mentions_integral(sym, notation, seen=None):
    """Whether an integral sign occurs anywhere in a parsed expression.

    A fold may only consume a value that no longer holds an unevaluated
    integral; without this the refusal would arrive from the derivative
    check, which cannot say what the agent should do instead."""
    if seen is None:
        seen = set()
    if sym is None or isinstance(sym, Value):
        return False
    if isinstance(sym, (list, tuple)):
        return any(_mentions_integral(s, notation, seen) for s in sym)
    if isinstance(sym, Symbol):
        if sym.name == '\\int':
            return True
        if id(sym) in seen:
            return False
        seen.add(id(sym))
    f = notation.get(sym)
    if f is None:
        return False
    if isinstance(f.sym, Symbol) and f.sym.name == '\\int':
        return True
    return _mentions_integral(list(f.args), notation, seen)


def _split_integration_constant(value, var, integrand):
    """Split a recorded antiderivative into its body and the constant of
    integration riding on it, so a fold carries exactly ONE constant
    instead of accumulating one per closed sub-integral.

    A trailing signed term counts as the constant only when it is a bare
    plain symbol that is neither the integration variable nor free in the
    integrand being closed — a genuine parameter is never absorbed.
    Returns ``(body, absorbed_name_or_None)``."""
    try:
        sym, notation = parse_latex(value)
        isym, inotation = parse_latex(integrand)
    except PrimitiveError:
        return value, None
    keep = free_symbols(isym, inotation) | {var}
    f = notation.getf(sym, Notation.S_LIST)
    if f is None or len(f.args) < 2:
        return value, None
    last = f.args[-1]
    signed = notation.vgetf(last, [Notation.PLUS, Notation.MINUS])
    inner = signed.args[0] if signed is not None else last
    if not (isinstance(inner, Symbol) and notation.get(inner) is None):
        return value, None
    if inner.name in keep or inner.name in Notation.styles:
        return value, None
    rest = tuple(f.args[:-1])
    body_sym = rest[0] if len(rest) == 1 \
        else notation.setf(Notation.S_LIST, rest)
    body = write_latex(body_sym, notation)
    try:
        parse_latex(body)
    except PrimitiveError:
        return value, None
    return body, inner.name


def integrate_by_parts_close(expr, var, u, dv, remaining):
    """Close one indefinite by-parts split by folding the recorded value
    of its remaining integral back in: ``u v - \\int v du`` becomes
    ``u v - (that value)``, carrying exactly one constant of integration.

    This is the move that lets a by-parts CHAIN terminate. It re-derives
    the split mechanically from u and dv rather than reading a recorded
    ``u v`` back, and the folded result is checked as an antiderivative of
    the original integrand in its own right."""
    args = {'expr': expr, 'var': var, 'u': u, 'dv': dv,
            'remaining': remaining}
    pieces = _by_parts_pieces(expr, var, u, dv)
    if isinstance(pieces, str):
        return _error('integrate_by_parts_close', args, pieces)
    if not isinstance(remaining, str) or not remaining.strip():
        return _error('integrate_by_parts_close', args,
                      'the remaining integral has no recorded value')
    try:
        rsym, rnotation = parse_latex(remaining)
    except PrimitiveError as e:
        return _error('integrate_by_parts_close', args,
                      f'the recorded value is malformed: {e}')
    if _mentions_integral(rsym, rnotation):
        return _error(
            'integrate_by_parts_close', args,
            f'the recorded value of {pieces["remaining"]!r} still holds an '
            'unevaluated integral; close that integral first, then fold')
    body, absorbed = _split_integration_constant(remaining, var,
                                                 pieces['integrand'])
    if _is_sum_str(body) or body.lstrip().startswith('-'):
        body = _paren(body)
    assembled = f'{pieces["uv"]} - {body}'
    try:
        asym, anotation = parse_latex(assembled)
        const = _fresh_constant(free_symbols(asym, anotation) | {var})
        result = f'{assembled} + {const}'
        parse_latex(result)
    except PrimitiveError as e:
        return _error('integrate_by_parts_close', args,
                      f'internal: unparseable fold: {e}')

    # Symbolic gate, mirroring integrate_assemble: a wrong recorded value
    # (or a wrong sign) must be refused HERE, with the arithmetic named,
    # rather than admitted with a disagreeing check.
    derivative = differentiate(result, var)
    if not derivative.get('ok'):
        return _error('integrate_by_parts_close', args,
                      'cannot differentiate the folded result: '
                      + derivative.get('error', 'unknown error'))
    if (derivative.get('check') or {}).get('status') == 'disagree':
        return _error('integrate_by_parts_close', args,
                      'internal: the derivative of the folded result failed '
                      'its own numeric spot-check; the engine, not the fold, '
                      'is suspect')
    equality = equal_exprs(derivative['result'], pieces['integrand'])
    if not (equality.get('ok') and equality.get('verdict') == 'yes'):
        return _error(
            'integrate_by_parts_close', args,
            f'the folded result is not an antiderivative of '
            f'{pieces["integrand"]!r} — check the recorded value of '
            f'{pieces["remaining"]!r} (verdict: '
            f'{equality.get("verdict", "error")})')

    rec = _result('integrate_by_parts_close', args, expr, result,
                  assumptions=pieces['assumptions'],
                  extra={'u': u, 'du': pieces['du'], 'v': pieces['v'],
                         'dv': dv,
                         'remaining_integral': pieces['remaining'],
                         'remaining_value': remaining,
                         'constant': const,
                         'absorbed_constant': absorbed})
    rec['check'] = _derivative_check(result, pieces['integrand'], var)
    if rec['check'].get('status') == 'agree':
        rec['check']['method'] = (
            'central-difference on the folded antiderivative')
    return rec


def integrate_substitute(expr, var, u_expr, u_var, new_integrand,
                         assuming=None):
    """u-substitution with the agent's choice of u = u_expr and the
    integrand rewritten in u_var. Verifies mechanically that
    new_integrand[u_var := u_expr] * du/dx equals the original integrand,
    then returns \\int new_integrand d u_var. Substitute u_expr back after
    integrating the transformed integral.

    The identity is checked ON THE INTEGRAND'S DOMAIN: a point where the
    integrand is undefined is outside the claim, not a counterexample,
    while a point where the integrand is defined and the reconstruction
    is not still refuses.  Measured (live, Codex): `u = x^4` on
    `\\ln^2 x/(1+x^4)` — the correct `\\ln^2 u/(64 u^{3/4}(1+u))` was refused
    three times because `\\ln^2(x^4)` is defined at negative x where
    `\\ln x` is not, and a symmetric domain-mismatch read that as `no`.

    ``assuming`` states the region the substitution is claimed on
    (`x > 0` for a `u = x^4` that is not invertible on the whole line,
    where `(x^4)^{3/4}` is `|x|^3`): the check samples only there and
    the region is recorded as the step's assumption, never established."""
    args = {'expr': expr, 'var': var, 'u_expr': u_expr, 'u_var': u_var,
            'new_integrand': new_integrand}
    if assuming is not None:
        args['assuming'] = assuming
    assumed, assume_error = _assumption_records(assuming)
    if assume_error is not None:
        return _error('integrate_substitute', args, assume_error)
    try:
        sym, notation, integrand_latex = _integrand(expr, var)
        usym, unotation = parse_latex(u_expr)
        nsym, nnotation = parse_latex(new_integrand)
        vsym, vnotation = parse_latex(u_var)
    except PrimitiveError as e:
        return _error('integrate_substitute', args, str(e))
    if not (isinstance(vsym, Symbol) and vnotation.get(vsym) is None):
        return _error('integrate_substitute', args,
                      f'u_var must be a plain symbol, got {u_var!r}')
    if u_var == var:
        return _error('integrate_substitute', args,
                      'u_var must differ from the integration variable')
    if u_var in free_symbols(sym, notation):
        return _error('integrate_substitute', args,
                      f'{u_var!r} already occurs in the integrand; '
                      'pick a fresh variable')
    if var not in free_symbols(usym, unotation):
        return _error('integrate_substitute', args,
                      f'u must depend on {var!r}')
    if var in free_symbols(nsym, nnotation):
        return _error('integrate_substitute', args,
                      f'the new integrand must not mention {var!r}; '
                      f'write it in terms of {u_var!r} only')
    # a u-free new integrand is NOT refused: `u = \tanh x` turns
    # \int \frac{1}{\cosh^2 x} dx into \int 1 \, du, and the mechanical
    # gate below (new_integrand[u := u_expr] * du/dx == integrand) is
    # the authority either way — a wrong constant fails it
    du_rec = differentiate(u_expr, var)
    if not du_rec.get('ok'):
        return _error('integrate_substitute', args,
                      f'cannot differentiate u: {du_rec.get("error")}')
    if u_var in free_symbols(nsym, nnotation):
        back_rec = substitute(new_integrand, u_var, u_expr)
        if not back_rec.get('ok'):
            return _error('integrate_substitute', args,
                          f'cannot check the rewrite: '
                          f'{back_rec.get("error")}')
        back = back_rec['result']
    else:
        # u-free integrand: the back-substitution is the identity
        back = new_integrand
    du = du_rec['result']
    reconstructed = _d_mul(_paren(back), _paren(du))
    eq = equal_exprs(reconstructed, integrand_latex, assuming=assuming,
                     on_domain_of='expr2')
    if not (eq.get('ok') and eq.get('verdict') == 'yes'):
        detail = f'verdict: {eq.get("verdict", "error")}'
        if eq.get('counterexample'):
            detail += f', counterexample {eq["counterexample"]}'
        if eq.get('reason'):
            detail += f'; {eq["reason"]}'
        return _error(
            'integrate_substitute', args,
            f'new_integrand[{u_var} := {u_expr}] * du/d{var} does not '
            f'equal the integrand on its domain ({detail}); if the '
            f'substitution is claimed on a region only, state it with '
            f'assuming (e.g. "{var} > 0")')
    # a leading minus would parse as `\int` minus the rest, not as a
    # negative integrand - parenthesize sums and negatives alike
    body = new_integrand.strip()
    if _is_sum_str(body) or body.startswith('-'):
        body = _paren(body)
    result = f'\\int {body} \\, d {u_var}'
    try:
        parse_latex(result)
    except PrimitiveError as e:
        return _error('integrate_substitute', args,
                      f'internal: unparseable result: {e}')
    rec = _result('integrate_substitute', args, expr, result,
                  assumptions=[{'text': f'assuming {a["text"]}',
                                'display': f'assuming ${a["text"]}$',
                                'constraint': a['constraint']}
                               for a in assumed] or None,
                  extra={'u': f'{u_var} = {u_expr}', 'du': du,
                         'back_substitute': {'var': u_var, 'value': u_expr}})
    # the substitution identity was verified by equal?; surface it as the
    # step check
    check = {'status': 'agree',
             'method': f'substitution identity via equal? ({eq["method"]})'}
    if 'samples' in eq:
        check['samples'] = eq['samples']
    if eq.get('undefined_points'):
        check['undefined_points'] = eq['undefined_points']
    rec['check'] = _merge_checks(check,
                                 du_rec.get('check', {'status': 'skipped'}))
    if rec['check'].get('status') == 'agree':
        rec['check']['method'] = check['method']
    return rec


def integrate_rewrite(expr, var, new_integrand):
    """Congruence under the integral sign: replace the integrand with an
    agent-proposed expression that equal? confirms is the same function
    (e.g. a partial-fraction decomposition). The equality is the checked
    content; the integral wrapper is carried along unchanged."""
    args = {'expr': expr, 'var': var, 'new_integrand': new_integrand}
    try:
        sym, notation, integrand_latex = _integrand(expr, var)
        parse_latex(new_integrand)
    except PrimitiveError as e:
        return _error('integrate_rewrite', args, str(e))
    eq = equal_exprs(new_integrand, integrand_latex)
    if not (eq.get('ok') and eq.get('verdict') == 'yes'):
        return _error('integrate_rewrite', args,
                      f'new integrand is not mechanically equal to the '
                      f'current one (verdict: '
                      f'{eq.get("verdict", "error")})')
    # a leading minus would parse as `\int` minus the rest, not as a
    # negative integrand - parenthesize sums and negatives alike
    body = new_integrand.strip()
    if _is_sum_str(body) or body.startswith('-'):
        body = _paren(body)
    result = f'\\int {body} \\, d {var}'
    try:
        parse_latex(result)
    except PrimitiveError as e:
        return _error('integrate_rewrite', args,
                      f'internal: unparseable result: {e}')
    rec = _result('integrate_rewrite', args, expr, result,
                  extra={'integrand': integrand_latex})
    check = {'status': 'agree',
             'method': f'integrand equality via equal? ({eq["method"]})'}
    if 'samples' in eq:
        check['samples'] = eq['samples']
    rec['check'] = check
    return rec


def integrate_linearity(expr, var):
    """Sum rule: split the integral of a top-level sum into a signed sum
    of integrals, one per term. Purely structural, hence exact; constant
    factors stay inside their sub-integrals."""
    args = {'expr': expr, 'var': var}
    try:
        sym, notation, integrand_latex = _integrand(expr, var)
    except PrimitiveError as e:
        return _error('integrate_linearity', args, str(e))
    while True:
        g = notation.vgetf(sym, [Notation.GROUP, Notation.V_GROUP,
                                 Notation.S_GROUP])
        # bracket operators (|...|, floor, ceiling) are not grouping
        if g is None or Notation.is_semantic_bracket(g):
            break
        sym = g.args[0]
    f = notation.getf(sym, Notation.S_LIST)
    if f is None:
        return _error('integrate_linearity', args,
                      'integrand is not a top-level sum; nothing to '
                      'split')
    parts = []
    for t in f.args:
        sign = notation.vgetf(t, [Notation.PLUS, Notation.MINUS])
        if sign is not None:
            inner = sign.args[0]
            neg = sign.sym == Notation.MINUS
        else:
            inner = t
            neg = False
        body = write_latex(inner, notation)
        if _is_sum_str(body) or body.lstrip().startswith('-'):
            body = _paren(body)
        parts.append(('-' if neg else '+', f'\\int {body} \\, d {var}'))
    pieces = [p for _, p in parts]
    terms = [{'sign': -1 if sign == '-' else 1, 'integral': piece}
             for sign, piece in parts]
    result = ('-' if parts[0][0] == '-' else '') + parts[0][1]
    for sgn, piece in parts[1:]:
        result += f' {sgn} {piece}'
    try:
        parse_latex(result)
    except PrimitiveError as e:
        return _error('integrate_linearity', args,
                      f'internal: unparseable result: {e}')
    return _result('integrate_linearity', args, expr, result,
                   check={'status': 'exact',
                          'method': 'linearity of the integral'},
                   extra={'integrals': pieces, 'terms': terms})


def integrate_assemble(expr, var, antiderivatives):
    """Assemble the signed results of an ``integrate_linearity`` split.

    ``antiderivatives`` is ordered exactly like the split's ``terms``.  The
    do! tool supplies these values from ledger step ids, rather than letting
    the agent retype them.  This primitive independently differentiates each
    value against its corresponding integrand, constructs the signed sum,
    and adds one fresh constant.
    """
    args = {'expr': expr, 'var': var,
            'antiderivatives': list(antiderivatives)
            if isinstance(antiderivatives, (list, tuple))
            else antiderivatives}
    if not isinstance(antiderivatives, (list, tuple)):
        return _error('integrate_assemble', args,
                      'antiderivatives must be an ordered list')
    split = integrate_linearity(expr, var)
    if not split.get('ok'):
        return _error('integrate_assemble', args,
                      'cannot assemble without a linearity split: '
                      + split.get('error', 'unknown error'))
    terms = split['terms']
    if len(antiderivatives) != len(terms):
        return _error(
            'integrate_assemble', args,
            f'expected {len(terms)} antiderivatives in linearity order, '
            f'got {len(antiderivatives)}')

    checked = []
    rendered = []
    for i, (term, candidate) in enumerate(zip(terms, antiderivatives), 1):
        if not isinstance(candidate, str) or not candidate.strip():
            return _error('integrate_assemble', args,
                          f'piece {i} has no antiderivative')
        try:
            parse_latex(candidate)
            _, _, integrand = _integrand(term['integral'], var)
        except PrimitiveError as e:
            return _error('integrate_assemble', args,
                          f'piece {i} is malformed: {e}')
        derivative = differentiate(candidate, var)
        if not derivative.get('ok'):
            return _error('integrate_assemble', args,
                          f'cannot differentiate piece {i}: '
                          + derivative.get('error', 'unknown error'))
        equality = equal_exprs(derivative['result'], integrand)
        if not (equality.get('ok') and equality.get('verdict') == 'yes'):
            return _error(
                'integrate_assemble', args,
                f'ledger result for piece {i} is not an antiderivative of '
                f'{integrand!r} (verdict: '
                f'{equality.get("verdict", "error")})')
        checked.append({'piece': i,
                        'derivative': derivative['result'],
                        'method': equality.get('method', 'equal?')})
        rendered.append(('-' if term['sign'] < 0 else '+',
                         _paren(candidate)))

    first_sign, first = rendered[0]
    assembled = ('-' if first_sign == '-' else '') + first
    for sign, candidate in rendered[1:]:
        assembled += f' {sign} {candidate}'
    try:
        asym, anotation = parse_latex(assembled)
        const = _fresh_constant(free_symbols(asym, anotation) | {var})
        result = f'{assembled} + {const}'
        parse_latex(result)
        _, _, original_integrand = _integrand(expr, var)
    except PrimitiveError as e:
        return _error('integrate_assemble', args,
                      f'internal: unparseable assembly: {e}')

    # Defense in depth: the per-piece equalities check the provenance
    # mapping; this final symbolic check checks our signed construction.
    derivative = differentiate(result, var)
    if not derivative.get('ok'):
        return _error('integrate_assemble', args,
                      'cannot differentiate the assembled result: '
                      + derivative.get('error', 'unknown error'))
    if (derivative.get('check') or {}).get('status') == 'disagree':
        # An internally-consumed record whose own spot-check failed must
        # never be trusted as truth. Live: a sign bug made differentiate
        # return ok with a disagreeing check, this function compared the
        # wrong derivative downstream, and the refusal blamed the
        # assembly the agent had built correctly.
        return _error('integrate_assemble', args,
                      'internal: the derivative of the assembled result '
                      'failed its own numeric spot-check; the engine, not '
                      'the assembly, is suspect')
    equality = equal_exprs(derivative['result'], original_integrand)
    if not (equality.get('ok') and equality.get('verdict') == 'yes'):
        return _error('integrate_assemble', args,
                      'internal: assembled derivative does not equal the '
                      f'original integrand (verdict: '
                      f'{equality.get("verdict", "error")})')

    rec = _result('integrate_assemble', args, expr, result,
                  extra={'constant': const, 'pieces': checked,
                         'linearity_terms': terms})
    rec['check'] = _derivative_check(result, original_integrand, var)
    if rec['check'].get('status') == 'agree':
        rec['check']['method'] = (
            'per-piece derivatives + signed linearity')
    return rec


def integrate_definite(expr, var, antiderivative, upper_limit=None,
                       lower_limit=None):
    """Evaluate a definite integral from a RECORDED antiderivative
    (Fundamental Theorem of Calculus, part 2).

    ``expr`` is the definite integral ``\\int_a^b f \\, d<var>`` itself;
    ``antiderivative`` is the result of an earlier recorded integration
    step (the do! tool supplies it from a ledger step id rather than
    letting the agent retype it).  This primitive independently
    re-differentiates the antiderivative against the integrand, then
    builds ``F(b) - F(a)`` by substitution — any fresh ``+ C`` riding on
    the recorded antiderivative cancels in the following expand.

    When the antiderivative's SPELLING is singular at a bound (the
    classic ``\\arctan(c \\tan x)`` at ``\\pi/2``), substitution is the
    wrong move: the honest endpoint value is the one-sided limit of the
    antiderivative from inside the interval.  ``upper_limit`` /
    ``lower_limit`` carry that RECORDED limit value (the do! tool
    supplies each from a limit step id whose input is checked to be
    exactly ``\\lim_{var \\to bound^∓} <antiderivative>``); the endpoint
    then uses the recorded value and an assumption states the continuous
    extension.  The check leg re-integrates the integrand by quadrature
    and never touches F, so a lying endpoint value is refused
    regardless of its provenance.  Continuity of the integrand on [a,b]
    is recorded as an assumption, not proved — though the quadrature leg
    refuses outright when it lands on an interior domain break, which is
    exactly the case where F(b) - F(a) is the classic wrong answer."""
    args = {'expr': expr, 'var': var, 'antiderivative': antiderivative}
    if upper_limit is not None:
        args['upper_limit'] = upper_limit
    if lower_limit is not None:
        args['lower_limit'] = lower_limit
    parts = definite_integral_parts(expr, var)
    if parts is None:
        return _error(
            'integrate_definite', args,
            'expr must be a definite integral \\int_a^b f \\, d<var> '
            'with both bounds present (for indefinite integrals use the '
            'other integration tactics)')
    _var, integrand, lower, upper = parts
    if not isinstance(antiderivative, str) or not antiderivative.strip():
        return _error('integrate_definite', args,
                      'antiderivative must be a recorded result')
    try:
        parse_latex(antiderivative)
    except PrimitiveError as e:
        return _error('integrate_definite', args,
                      f'antiderivative is malformed: {e}')
    derivative = differentiate(antiderivative, var)
    if not derivative.get('ok'):
        return _error('integrate_definite', args,
                      'cannot differentiate the antiderivative: '
                      + derivative.get('error', 'unknown error'))
    equality = equal_exprs(derivative['result'], integrand)
    if not (equality.get('ok') and equality.get('verdict') == 'yes'):
        return _error(
            'integrate_definite', args,
            f'the recorded value is not an antiderivative of '
            f'{integrand!r} (verdict: '
            f'{equality.get("verdict", "error")})')
    assumptions = [{
        'text': f'{integrand} is continuous on '
                f'[{lower}, {upper}]',
        'display': f'${integrand}$ is continuous on '
                   f'$[{lower}, {upper}]$'}]
    endpoint_values = []
    for tag, bound, endpoint_limit in (('upper', upper, upper_limit),
                                       ('lower', lower, lower_limit)):
        if endpoint_limit is not None:
            try:
                ls, ln = parse_latex(endpoint_limit)
            except PrimitiveError as e:
                return _error('integrate_definite', args,
                              f'{tag} endpoint limit is malformed: {e}')
            if var in free_symbols(ls, ln):
                return _error('integrate_definite', args,
                              f'{tag} endpoint limit still contains '
                              f'{var}')
            endpoint_values.append(endpoint_limit)
            side = 'below' if tag == 'upper' else 'above'
            assumptions.append({
                'text': (f'the antiderivative extends continuously to '
                         f'{var} = {bound} (one-sided limit from '
                         f'{side} recorded)'),
                'display': (f'the antiderivative extends continuously '
                            f'to ${var} = {bound}$ (one-sided limit '
                            f'from {side} recorded)')})
            continue
        at_bound = substitute(antiderivative, var, bound)
        if not at_bound.get('ok'):
            return _error('integrate_definite', args,
                          f'cannot substitute the {tag} bound: '
                          + at_bound.get('error', 'unknown error'))
        endpoint_values.append(at_bound['result'])
    result = (f'{_paren(endpoint_values[0])} - '
              f'{_paren(endpoint_values[1])}')
    try:
        parse_latex(result)
    except PrimitiveError as e:
        return _error('integrate_definite', args,
                      f'internal: unparseable evaluation: {e}')
    rec = _result(
        'integrate_definite', args, expr, result,
        assumptions=assumptions,
        extra={'integrand': integrand, 'lower': lower, 'upper': upper})
    rec['check'] = numeric_definite_check(expr, var, result)
    return rec


def _improper_parts(expr, var, truncated):
    """Shared reader for the improper endpoint door: which bound of
    ``expr`` the ``truncated`` integral replaces, with what variable,
    approached from which side.  Returns a dict, or an error string.
    One reader on purpose — the tactic, the session adapter, and the
    replay validator must never disagree about this boundary."""
    parts = definite_integral_parts(expr, var)
    if parts is None:
        return ('expr must be a definite integral \\int_a^b f \\, d<var> '
                'with both bounds present')
    _var, integrand, lower, upper = parts
    infinities = {}
    for tag, bound in (('lower', lower), ('upper', upper)):
        try:
            bsym, bn = parse_latex(bound)
        except PrimitiveError as e:
            return f'bound {bound!r} is malformed: {e}'
        infinities[tag] = _infinity_sign(bsym, bn)
    if infinities['lower'] is not None and infinities['upper'] is not None:
        return ('both bounds are infinite; split the integral at a '
                'finite point first')
    if infinities['upper'] == -1 or infinities['lower'] == 1:
        return ('the infinite bound is on the wrong side; reorient the '
                'integral first')
    tparts = definite_integral_parts(truncated, var)
    if tparts is None:
        return ('truncated must be a definite integral over the same '
                'variable')
    _tvar, t_integrand, t_lower, t_upper = tparts
    if not same_expression(integrand, t_integrand):
        return ('the truncated integrand differs from the integral '
                'being closed')
    lower_kept = same_expression(lower, t_lower)
    upper_kept = same_expression(upper, t_upper)
    if lower_kept and upper_kept:
        return ('the truncated integral must replace the singular bound '
                'with a fresh variable')
    if not (lower_kept or upper_kept):
        return ('the truncated integral must keep one bound and replace '
                'only the other')
    if lower_kept:
        side, bound, replaced, direction = 'upper', upper, t_upper, 'left'
    else:
        side, bound, replaced, direction = 'lower', lower, t_lower, 'right'
    other = 'lower' if side == 'upper' else 'upper'
    if infinities[other] is not None:
        return (f'the truncated integral must replace the infinite '
                f'{other} bound, not the finite one')
    if infinities[side] is not None:
        # the infinite door: the truncation point runs away instead of
        # approaching a finite singularity, and the at-infinity limit
        # spelling is two-sided (no direction marker)
        kind = 'infinite'
        bound = '\\infty' if infinities[side] > 0 else '-\\infty'
        direction = 'two-sided'
    else:
        kind = 'singular'
    try:
        tsym, tn = parse_latex(replaced)
    except PrimitiveError as e:
        return f'truncation bound {replaced!r} is malformed: {e}'
    bound_var = _plain_symbol_name(tsym, tn)
    if bound_var is None or _int_literal(tsym, tn) is not None:
        return ('the truncation bound must be a bare fresh variable, '
                f'not {replaced!r}')
    taken = set(free_symbols(*parse_latex(integrand)))
    for latex in (lower, upper):
        taken |= free_symbols(*parse_latex(latex))
    if bound_var == var or bound_var in taken:
        return (f'the truncation variable {bound_var!r} must be fresh: '
                'it appears in the integral itself')
    return {'integrand': integrand, 'lower': lower, 'upper': upper,
            'side': side, 'bound': bound, 'bound_var': bound_var,
            'direction': direction, 'kind': kind}


def integrate_improper(expr, var, truncated, truncated_value,
                       limit_value):
    """Close an improper endpoint integral by its definitional reading
    (the infinite-object door: value = limit of the truncated integrals
    from inside the interval).

    ``expr`` is the definite integral whose integrand is singular at one
    finite bound; ``truncated`` is the same integral with that bound
    replaced by a fresh variable, ``truncated_value`` its RECORDED
    evaluation (an earlier `integrate_definite` step — the do! tool and
    the CLI supply both from a ledger step id), and ``limit_value`` the
    RECORDED one-sided limit of that evaluation at the replaced bound.
    The step computes nothing new: it certifies that the two cited
    pieces compose into exactly the definitional limit, records the
    reading and the half-open continuity assumption, and is checked by
    an independent leg that re-integrates the integrand itself over a
    graded truncation ladder and extrapolates — never touching either
    cited piece.  A ladder that does not settle certifies nothing: a
    divergent integral has no recordable limit step to cite, and its
    check finds no finite value in evidence."""
    args = {'expr': expr, 'var': var, 'truncated': truncated,
            'truncated_value': truncated_value,
            'limit_value': limit_value}
    info = _improper_parts(expr, var, truncated)
    if isinstance(info, str):
        return _error('integrate_improper', args, info)
    for tag, value in (('truncated_value', truncated_value),
                       ('limit_value', limit_value)):
        if not isinstance(value, str) or not value.strip():
            return _error('integrate_improper', args,
                          f'{tag} must be a recorded result')
        try:
            vsym, vn = parse_latex(value)
        except PrimitiveError as e:
            return _error('integrate_improper', args,
                          f'{tag} is malformed: {e}')
        if var in free_symbols(vsym, vn):
            return _error('integrate_improper', args,
                          f'{tag} still contains {var}')
    lsym, lnot = parse_latex(limit_value)
    if info['bound_var'] in free_symbols(lsym, lnot):
        return _error('integrate_improper', args,
                      'limit_value still contains the truncation '
                      f'variable {info["bound_var"]}')
    definitional = _limit_latex(info['bound_var'], info['bound'],
                                info['direction'], truncated)
    if info['kind'] == 'infinite':
        interval = (f'[{info["lower"]}, \\infty)'
                    if info['side'] == 'upper'
                    else f'(-\\infty, {info["upper"]}]')
        improper_at = (f'the integral has an infinite {info["side"]} '
                       'bound')
        improper_at_display = (f'infinite {info["side"]} bound')
    else:
        interval = (f'[{info["lower"]}, {info["upper"]})'
                    if info['side'] == 'upper'
                    else f'({info["lower"]}, {info["upper"]}]')
        improper_at = (f'the integral is improper at the {info["side"]} '
                       f'bound {var} = {info["bound"]}')
        improper_at_display = (f'improper at the {info["side"]} bound '
                               f'${var} = {info["bound"]}$')
    assumptions = [
        {'text': (f'{improper_at}; its value is read '
                  f'as {definitional} (the definitional limit of the '
                  'truncated integrals)'),
         'display': (f'{improper_at_display}: read as '
                     f'${definitional}$ (definitional limit)')},
        {'text': (f'{info["integrand"]} is continuous on {interval}'),
         'display': (f'${info["integrand"]}$ is continuous on '
                     f'${interval}$')},
    ]
    rec = _result(
        'integrate_improper', args, expr, limit_value,
        assumptions=assumptions,
        extra={'integrand': info['integrand'], 'lower': info['lower'],
               'upper': info['upper'], 'singular': info['side'],
               'improper_kind': info['kind'],
               'bound_var': info['bound_var']})
    rec['check'] = numeric_improper_check(expr, var, info['side'],
                                          limit_value,
                                          kind=info['kind'])
    return rec


def _uv_latex(u, v):
    """The boundary-term product spelling — ONE construction shared by
    the tactic, the session adapter, and the replay validator."""
    return _d_mul(_paren(u) if _is_sum_str(u) else u,
                  _paren(v) if _is_sum_str(v) or v.startswith('-') else v)


def _definite_bounds_info(expr, var):
    """(integrand, lower, upper, lo_inf, hi_inf) for a definite
    integral with at most one infinite bound, or an error string.
    Shared reader for the definite by-parts family."""
    parts = definite_integral_parts(expr, var)
    if parts is None:
        return ('expr must be a definite integral \\int_a^b f \\, '
                'd<var> with both bounds present')
    _v, integrand, lower, upper = parts
    try:
        ls, ln = parse_latex(lower)
        us, un = parse_latex(upper)
    except PrimitiveError as e:
        return f'malformed bound: {e}'
    lo_inf = _infinity_sign(ls, ln)
    hi_inf = _infinity_sign(us, un)
    if lo_inf is not None and hi_inf is not None:
        return ('both bounds are infinite; split the integral at a '
                'finite point first')
    if lo_inf == 1 or hi_inf == -1:
        return ('the infinite bound is on the wrong side; reorient the '
                'integral first')
    return integrand, lower, upper, lo_inf, hi_inf


def _by_parts_boundary(bound_latex, bound_inf, side):
    """(point_latex, direction) for the boundary term's limit at one
    end: at an infinite bound the plain at-infinity limit, at a finite
    bound the one-sided limit from inside the interval."""
    if bound_inf is not None:
        return ('\\infty' if bound_inf > 0 else '-\\infty'), 'two-sided'
    return bound_latex, ('left' if side == 'upper' else 'right')


def integrate_by_parts_definite(expr, var, u, dv, antiderivative,
                                upper_boundary, lower_boundary,
                                remaining, assuming=None):
    """Integration by parts over a DEFINITE (possibly improper)
    interval, assembled from recorded pieces:
    ``\\int_a^b u\\,dv = [uv]_a^b - \\int_a^b v\\,du``.

    ``antiderivative`` is v, a recorded integration of dv (re-verified
    here by differentiation); ``upper_boundary``/``lower_boundary`` are
    the recorded LIMIT values of the product u·v at each end (cited as
    limit steps by the do! tool and the CLI — at an improper end the
    boundary term IS a limit, and a finite-end value is the one-sided
    limit from inside); ``remaining`` is the recorded value of
    ``\\int_a^b v\\,du`` over the same bounds.  The step computes
    ``(upper - lower) - remaining`` and is checked by evaluating the
    ORIGINAL integral by doubly-improper quadrature at parameters
    sampled inside the stated ``assuming`` domain — never touching any
    cited piece.  Convergence at sampled parameters is evidence, not
    proof, and the record says so."""
    args = {'expr': expr, 'var': var, 'u': u, 'dv': dv,
            'antiderivative': antiderivative,
            'upper_boundary': upper_boundary,
            'lower_boundary': lower_boundary, 'remaining': remaining}
    if assuming is not None:
        args['assuming'] = assuming
    info = _definite_bounds_info(expr, var)
    if isinstance(info, str):
        return _error('integrate_by_parts_definite', args, info)
    integrand, lower, upper, lo_inf, hi_inf = info
    try:
        usym, unotation = parse_latex(u)
        parse_latex(dv)
        parse_latex(antiderivative)
    except PrimitiveError as e:
        return _error('integrate_by_parts_definite', args, str(e))
    if var not in free_symbols(usym, unotation):
        return _error('integrate_by_parts_definite', args,
                      f'u must depend on {var!r}')
    eq = equal_exprs(f'{_paren(u)} {_paren(dv)}', integrand)
    if not (eq.get('ok') and eq.get('verdict') == 'yes'):
        return _error('integrate_by_parts_definite', args,
                      f'u * dv must equal the integrand (verdict: '
                      f'{eq.get("verdict", "error")})')
    dv_check = differentiate(antiderivative, var)
    if not dv_check.get('ok'):
        return _error('integrate_by_parts_definite', args,
                      'cannot differentiate the antiderivative: '
                      + dv_check.get('error', 'unknown error'))
    veq = equal_exprs(dv_check['result'], dv)
    if not (veq.get('ok') and veq.get('verdict') == 'yes'):
        return _error('integrate_by_parts_definite', args,
                      'the recorded value is not an antiderivative of '
                      f'dv (verdict: {veq.get("verdict", "error")})')
    for tag, value in (('upper_boundary', upper_boundary),
                       ('lower_boundary', lower_boundary),
                       ('remaining', remaining)):
        if not isinstance(value, str) or not value.strip():
            return _error('integrate_by_parts_definite', args,
                          f'{tag} must be a recorded result')
        try:
            vsym, vn = parse_latex(value)
        except PrimitiveError as e:
            return _error('integrate_by_parts_definite', args,
                          f'{tag} is malformed: {e}')
        if var in free_symbols(vsym, vn):
            return _error('integrate_by_parts_definite', args,
                          f'{tag} still contains {var}')
    result = (f'\\left({_paren(upper_boundary)} - '
              f'{_paren(lower_boundary)}\\right) - '
              f'{_paren(remaining)}')
    try:
        parse_latex(result)
    except PrimitiveError as e:
        return _error('integrate_by_parts_definite', args,
                      f'internal: unparseable result: {e}')
    assumptions = []
    if assuming is not None:
        assumptions.append({'text': f'assuming {assuming}',
                            'display': f'assuming ${assuming}$',
                            'constraint': assuming})
    assumptions.append({
        'text': ('by parts over the whole interval: any improper bound '
                 'is read as a definitional limit, and the boundary '
                 'term values are the cited one-sided/at-infinity '
                 'limits of u*v; convergence at the sampled parameter '
                 'values is evidence, not proof'),
        'display': ('by parts over the interval; improper bounds and '
                    'boundary terms read as limits; convergence at '
                    'sampled parameters is evidence, not proof')})
    rec = _result(
        'integrate_by_parts_definite', args, expr, result,
        assumptions=assumptions,
        extra={'integrand': integrand, 'lower': lower, 'upper': upper,
               'u': u, 'dv': dv})
    rec['check'] = numeric_known_integral_check(expr, var, result,
                                                assumptions)
    return rec


def integrate_known(expr, var):
    """Close an improper integral by a NAMED known-integral fact.

    The catalog is code-side and deliberately tiny — one fact today,
    Euler's reflection integral
    ``\\int_0^{+\\infty} \\frac{x^{s-1}}{1+x}\\,dx =
    \\frac{\\pi}{\\sin(\\pi s)}`` for ``0 < s < 1`` — and each fact is
    a narrow structural match (bounds 0 to +infinity, denominator
    ``1+x``, numerator a var-free-exponent power of the variable), with
    the domain recorded as sampling constraints and the value checked
    by doubly-improper quadrature at sampled parameters.  Like
    `limit_table`: named exact knowledge, mechanically re-checked,
    never a search."""
    args = {'expr': expr, 'var': var}
    parts = definite_integral_parts(expr, var)
    if parts is None:
        return _error('integrate_known', args,
                      'expr must be a definite integral')
    _v, integrand, lower, upper = parts
    try:
        ls, ln = parse_latex(lower)
        us, un = parse_latex(upper)
        fs, fn = parse_latex(integrand)
    except PrimitiveError as e:
        return _error('integrate_known', args, str(e))
    if _int_literal(ls, ln) != 0 or _infinity_sign(us, un) != 1:
        return _error('integrate_known', args,
                      'no known fact matches these bounds (the catalog '
                      'covers \\int_0^{+\\infty})')
    def power_of_var(a):
        """Exponent latex when ``a`` is the bare variable or a var-free
        power of it, else None."""
        ap = _peel_groups(a, fn)
        if _is_bare_var(ap, fn, var):
            return '1'
        idx = fn.getf(ap, Notation.INDEX)
        if idx is None:
            return None
        sub, sup_l, power, sup_r = idx.args[1]
        if (power is None or sub is not None or sup_l is not None
                or sup_r is not None
                or not _is_bare_var(idx.args[0], fn, var)):
            return None
        psym = _peel_groups(power, fn) if isinstance(power, Symbol) \
            else power
        if isinstance(psym, Symbol) and var in free_symbols(psym, fn):
            return None
        return write_latex(psym, fn)

    inner = _peel_groups(fs, fn)
    plist = fn.getf(inner, Notation.P_LIST)
    factors = list(plist.args) if plist is not None else [inner]
    no_match = _error('integrate_known', args,
                      'no known fact matches this integrand (the '
                      'catalog holds c * \\frac{x^{s-1}}{1+x} with a '
                      'var-free c)')
    exp_latex = None
    seen_den = False
    consts = []
    for a in factors:
        if isinstance(a, Symbol) and fn.get(a) is None \
                and a.name in Notation.styles:
            continue
        if var not in free_symbols(a, fn):
            consts.append(write_latex(_peel_groups(a, fn), fn))
            continue
        af = fn.get(_peel_groups(a, fn))
        if af is not None and (af.sym == Notation.SLASH
                               or af.sym.name in FRAC_NAMES):
            num, den = af.args[0], af.args[1]
            den_latex = write_latex(_peel_groups(den, fn), fn)
            num_pow = power_of_var(num)
            den_eq = equal_exprs(den_latex, f'1+{var}')
            den_is_shift = (den_eq.get('ok')
                            and den_eq.get('verdict') == 'yes')
            if (num_pow is not None and den_is_shift
                    and exp_latex is None and not seen_den):
                exp_latex = num_pow
                seen_den = True
                continue
            if (num_pow is not None and exp_latex is None
                    and var not in free_symbols(den, fn)):
                exp_latex = num_pow
                consts.append(f'\\frac{{1}}{{{den_latex}}}')
                continue
            if (_int_literal(num, fn) == 1 and den_is_shift
                    and not seen_den):
                seen_den = True
                continue
            return no_match
        pw = power_of_var(a)
        if pw is not None and exp_latex is None:
            exp_latex = pw
            continue
        return no_match
    if exp_latex is None or not seen_den:
        return no_match
    s_latex = (f'({exp_latex})+1' if ('+' in exp_latex
                                      or '-' in exp_latex)
               else f'{exp_latex}+1')
    core_value = (f'\\frac{{\\pi}}{{\\sin\\left(\\pi '
                  f'\\left({s_latex}\\right)\\right)}}')
    value = _d_mul(*(consts + [core_value])) if consts else core_value
    assumptions = [
        {'text': f'{s_latex} > 0 (the reflection fact holds for '
                 f'0 < s < 1)',
         'display': f'${s_latex} > 0$',
         'constraint': f'{s_latex} > 0'},
        {'text': f'{s_latex} < 1 (the reflection fact holds for '
                 f'0 < s < 1)',
         'display': f'${s_latex} < 1$',
         'constraint': f'{s_latex} < 1'},
        {'text': ('Euler reflection: '
                  '\\int_0^{+\\infty} \\frac{x^{s-1}}{1+x} dx = '
                  '\\frac{\\pi}{\\sin(\\pi s)}; the improper bounds '
                  'are read as definitional limits'),
         'display': ('Euler reflection fact; improper bounds read as '
                     'definitional limits')},
    ]
    rec = _result('integrate_known', args, expr, value,
                  assumptions=assumptions,
                  extra={'fact': 'euler-reflection',
                         'integrand': integrand, 's': s_latex})
    rec['check'] = numeric_known_integral_check(expr, var, value,
                                                assumptions)
    return rec


def integrate_reduction(relation, var, param, shift, assuming=None):
    """Certify a proposed REDUCTION FORMULA: one definite/improper
    integral family related to itself at a shifted parameter.

    ``relation`` is the equality, e.g.
    ``\\int_0^{+\\infty} \\cosh^{-(n+1)}x\\,dx =
    \\frac{n-1}{n} \\int_0^{+\\infty} \\cosh^{-(n-1)}x\\,dx`` with
    ``param='n'``, ``shift=2``.  The structural fence is what keeps
    this narrower than an integral-equality oracle: the left side must
    be ONE integral, the right side exactly one integral with verbatim
    the same bounds and variable, whose integrand is mechanically equal
    to the LEFT integrand with ``param := param - shift`` — so the step
    can state a recurrence and nothing else.  The independent leg
    samples the parameter inside the stated ``assuming`` domain and
    evaluates BOTH sides by truncation quadrature.  Convergence at the
    sampled parameters is evidence, not proof, and the record says so;
    a divergent side stalls the ladder and certifies nothing."""
    args = {'relation': relation, 'var': var, 'param': param,
            'shift': shift}
    if assuming is not None:
        args['assuming'] = assuming
    try:
        shift_n = int(str(shift).strip())
    except ValueError:
        shift_n = None
    if not shift_n:
        return _error('integrate_reduction', args,
                      'shift must be a nonzero integer literal')
    try:
        parts = _relation_parts(relation)
    except PrimitiveError as e:
        return _error('integrate_reduction', args, str(e))
    if parts is None:
        return _error('integrate_reduction', args,
                      'relation must be a top-level relation')
    lsym, rsym, rel, rnot = parts
    if rel != '=':
        return _error('integrate_reduction', args,
                      'relation must be an equality')
    lhs_latex = write_latex(_peel_groups(lsym, rnot), rnot)
    rhs_latex = write_latex(_peel_groups(rsym, rnot), rnot)
    lparts = definite_integral_parts(lhs_latex, var)
    if lparts is None:
        return _error('integrate_reduction', args,
                      f'the left side must be a single definite '
                      f'integral in {var!r}')
    _lv, f_latex, lower, upper = lparts
    scratch = Notation()
    walker = _IntegralPlaceholderer(rnot, scratch)
    walker(rsym)
    if len(walker.specs) != 1:
        return _error('integrate_reduction', args,
                      'the right side must contain exactly one integral')
    _name, rvar, g_latex, r_lower, r_upper = walker.specs[0]
    if rvar != var:
        return _error('integrate_reduction', args,
                      'both sides must integrate over the same variable')
    if not (same_expression(lower, r_lower)
            and same_expression(upper, r_upper)):
        return _error('integrate_reduction', args,
                      'the bounds differ between the sides; a reduction '
                      'formula keeps them verbatim')
    if param == var or not param.strip():
        return _error('integrate_reduction', args,
                      'param must be a variable other than the '
                      'integration variable')
    fsym, fnot = parse_latex(f_latex)
    if param not in free_symbols(fsym, fnot):
        return _error('integrate_reduction', args,
                      f'{param!r} does not occur in the left integrand')
    spelled = (f'{param}-{shift_n}' if shift_n > 0
               else f'{param}+{-shift_n}')
    shifted = substitute(f_latex, param, spelled)
    if not shifted.get('ok'):
        return _error('integrate_reduction', args,
                      'cannot shift the left integrand: '
                      + shifted.get('error', 'unknown error'))
    gate = equal_exprs(shifted['result'], g_latex)
    if not (gate.get('ok') and gate.get('verdict') == 'yes'):
        return _error(
            'integrate_reduction', args,
            f'the right integrand is not the left integrand with '
            f'{param} := {spelled} (verdict: '
            f'{gate.get("verdict", "error")}) — only a recurrence of '
            'the same family can be stated here')
    assumptions = []
    if assuming is not None:
        assumptions.append({
            'text': f'assuming {assuming}',
            'display': f'assuming ${assuming}$',
            'constraint': assuming})
    assumptions.append({
        'text': ('both sides are read as definitional limits at any '
                 'improper bound; convergence at the sampled parameter '
                 'values is evidence, not proof'),
        'display': ('both sides read as definitional limits; '
                    'convergence at sampled parameters is evidence, '
                    'not proof')})
    rec = _result(
        'integrate_reduction', args, relation, relation,
        assumptions=assumptions,
        extra={'integrand': f_latex, 'lower': lower, 'upper': upper,
               'shift': shift_n})
    rec['check'] = numeric_reduction_check(lhs_latex, rhs_latex,
                                           assumptions=assumptions)
    return rec
