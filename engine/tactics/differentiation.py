#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Differentiation tactic and its independent derivative checker."""
import math
import random

from notation import Notation, Symbol
from value import Value
from polyrat import (RatFunc, NotInFragment, to_ratfunc,
                     ratfunc_to_notation, _index_power,
                     FUNCTION_NAMES as FUNC_NAMES)

from primitives import (
    FRAC_NAMES, PrimitiveError, EvalError, parse_latex, write_latex,
    canonical_or_same, definite_integral_parts, derivative_operator_parts,
    free_symbols, numeric_eval, _func_power, _func_arg_span, _sample_point,
    _simpson_panels, _result, _error, _paren, _is_sum_str,
)

# integral heads the derivative rule walk must never treat as ordinary
# product factors — and that the polyrat fast path must never atomize
# (an opaque atom is a ring CONSTANT to polynomial differentiation, so a
# spelling depending on the variable through its atom would silently
# differentiate to zero; measured before the guard existed)
_INT_HEADS = ('\\int', '\\iint', '\\iiint', '\\idotsint', '\\oint')

# ---------------------------------------------------------------------------
# primitive: differentiate
# ---------------------------------------------------------------------------

def _d_frac(a, b):
    return f'\\frac{{{a}}}{{{b}}}'


def _d_mul(*factors):
    fs = [f for f in factors if f != '1']
    if any(f == '0' for f in fs):
        return '0'
    if not fs:
        return '1'
    out = []
    for f in fs:
        if f.startswith('-') or _is_sum_str(f):
            out.append(_paren(f))
        else:
            out.append(f)
    return ' '.join(out)


def _d_add(*terms):
    ts = [t for t in terms if t != '0']
    if not ts:
        return '0'
    res = ts[0]
    for t in ts[1:]:
        res += t if t.startswith('-') else ' + ' + t
    return res


def _d_neg(a):
    if a == '0':
        return '0'
    # Sum-ness must be decided BEFORE the double-negation collapse: a
    # minus-led SUM string ('-A + B') starts with '-' but stripping that
    # character negates only its first term. Live: the derivative of a
    # partial-fraction antiderivative (an outer minus over exactly that
    # shape) came back with every later term's sign intact, and the
    # assembly's defense-in-depth check refused a correct 57-step run.
    if _is_sum_str(a):
        return '-' + _paren(a)
    if a.startswith('-'):
        return a[1:]
    return '-' + a


_DERIV_TABLE = {
    '\\sin': lambda u, du: _d_mul(f'\\cos{_paren(u)}', du),
    '\\cos': lambda u, du: _d_neg(_d_mul(f'\\sin{_paren(u)}', du)),
    '\\tan': lambda u, du: _d_frac(du, f'\\cos^{{2}}{_paren(u)}'),
    '\\cot': lambda u, du: _d_neg(_d_frac(du, f'\\sin^{{2}}{_paren(u)}')),
    '\\sinh': lambda u, du: _d_mul(f'\\cosh{_paren(u)}', du),
    '\\cosh': lambda u, du: _d_mul(f'\\sinh{_paren(u)}', du),
    '\\tanh': lambda u, du: _d_frac(du, f'\\cosh^{{2}}{_paren(u)}'),
    '\\ln': lambda u, du: _d_frac(du, u),
    '\\log': lambda u, du: _d_frac(du, _d_mul(u, '\\ln(10)')),
    '\\exp': lambda u, du: _d_mul(f'\\exp{_paren(u)}', du),
    '\\arcsin': lambda u, du: _d_frac(du, f'\\sqrt{{1 - {_paren(u)}^{{2}}}}'),
    '\\arccos': lambda u, du: _d_neg(
        _d_frac(du, f'\\sqrt{{1 - {_paren(u)}^{{2}}}}')),
    '\\arctan': lambda u, du: _d_frac(du, f'1 + {_paren(u)}^{{2}}'),
}


def _diff(sym, notation, var):
    """Return (expr_latex, derivative_latex)."""
    if isinstance(sym, Value):
        return write_latex(sym, notation), '0'
    if not isinstance(sym, Symbol):
        raise PrimitiveError(f'cannot differentiate term {sym!r}')
    f = notation.get(sym)
    if f is None:
        s = sym.name
        if s in FUNC_NAMES:
            raise PrimitiveError(
                f'{s} reached as a bare factor; cannot differentiate')
        if s == var:
            return s, '1'
        return s, '0'
    op = f.sym
    if op in (Notation.GROUP, Notation.V_GROUP):
        if Notation.is_semantic_bracket(f):
            name = Notation.BRACKET_NAMES[f.props['br']]
            raise PrimitiveError(
                f'cannot differentiate {name} (not in the rule set)')
        e, d = _diff(f.args[0], notation, var)
        return _paren(e), d
    if op == Notation.PLUS:
        return _diff(f.args[0], notation, var)
    if op == Notation.MINUS:
        e, d = _diff(f.args[0], notation, var)
        return _d_neg(e), _d_neg(d)
    if op == Notation.S_LIST:
        exprs, derivs = [], []
        for t in f.args:
            sign = notation.vgetf(t, [Notation.PLUS, Notation.MINUS])
            if sign is not None and sign.sym == Notation.MINUS:
                e, d = _diff(sign.args[0], notation, var)
                e, d = _d_neg(e), _d_neg(d)
            elif sign is not None:
                e, d = _diff(sign.args[0], notation, var)
            else:
                e, d = _diff(t, notation, var)
            exprs.append(e)
            derivs.append(d)
        return _d_add(*exprs), _d_add(*derivs)
    if op == Notation.P_LIST:
        return _diff_product(f.args, notation, var)
    if op == Notation.SLASH or op.name in FRAC_NAMES:
        u_e, u_d = _diff(f.args[0], notation, var)
        v_e, v_d = _diff(f.args[1], notation, var)
        expr = _d_frac(u_e, v_e)
        if v_d == '0':
            return expr, _d_frac(u_d, v_e)
        num = _d_add(_d_mul(u_d, v_e), _d_neg(_d_mul(u_e, v_d)))
        return expr, _d_frac(num, f'{_paren(v_e)}^{{2}}')
    if op == Notation.INDEX:
        return _diff_power(f, notation, var)
    if op == Notation.FUNC:
        fname, arg = f.args[0], f.args[1]
        if isinstance(fname, Symbol) and fname.name in _DERIV_TABLE:
            u_e, u_d = _diff(arg, notation, var)
            expr = f'{fname.name}{_paren(u_e)}'
            return expr, _DERIV_TABLE[fname.name](u_e, u_d)
        raise PrimitiveError(f'no derivative rule for {fname!r}')
    if op.name == '\\sqrt' and len(f.args) == 1:
        u_e, u_d = _diff(f.args[0], notation, var)
        expr = f'\\sqrt{{{u_e}}}'
        return expr, _d_frac(u_d, f'2 \\sqrt{{{u_e}}}')
    raise PrimitiveError(f'no derivative rule for {op.name}')


def _refuse_integral_factor(args, notation):
    """An integral-shaped product is a binder, not a product: the rule
    walk must refuse it rather than product-rule across the integral sign
    (measured: d/dx \\int x^2 dx once returned `\\int 2x dx + \\int x^2 d`).
    The binder captures rightward from WHEREVER the `\\int` sits, so the
    scan covers every factor, not only the head — measured before this:
    `2\\int x^2 dx + 1` and `x \\int e^x dx` product-ruled across the
    sign and recorded `2\\int 2x dx + 2\\int x^2 d` with a skipped check."""
    for a in args:
        base = a
        idx = notation.getf(base, Notation.INDEX)
        if idx is not None:
            base = idx.args[0]
        if (isinstance(base, Symbol) and notation.get(base) is None
                and base.name in _INT_HEADS):
            if idx is not None:
                raise PrimitiveError(
                    'a definite integral inside a larger expression: '
                    'differentiate the integral as its own step, then '
                    'combine the pieces')
            raise PrimitiveError(
                'cannot differentiate an unevaluated indefinite '
                'integral (the derivative rules do not reach across an '
                'integral sign); integrate first, then differentiate '
                'the result')


def _diff_product(args, notation, var):
    # segment the p-list into differentiable units (function applications
    # bind the factors that follow them, up to the next function name)
    units = []
    args = [a for a in args if not (isinstance(a, Symbol)
                                    and a.name in Notation.styles)]
    _refuse_integral_factor(args, notation)

    def is_func_head(a):
        return _is_func_symbol(a, notation) or _diff_func_power(a, notation)

    i = 0
    while i < len(args):
        a = args[i]
        head = is_func_head(a)
        if head:
            fname, power = (a.name, None) if head is True else head
            inner, j = _func_arg_span(args, i, notation,
                                      lambda t: bool(is_func_head(t)))
            if not inner:
                raise PrimitiveError(f'{fname} without argument')
            units.append(('func', fname, power, inner))
            i = j
        else:
            units.append(('expr', a))
            i += 1
    exprs, derivs = [], []
    for u in units:
        if u[0] == 'expr':
            e, d = _diff(u[1], notation, var)
        else:
            _, fname, power, inner = u
            u_e, u_d = _prod_diff(inner, notation, var)
            base_e = f'{fname}{_paren(u_e)}'
            base_d = _DERIV_TABLE[fname](u_e, u_d)
            if power is None:
                e, d = base_e, base_d
            else:
                n = _index_power(power, notation)
                e = f'{fname}^{{{n}}}{_paren(u_e)}'
                # d/dx f^n(u) = n f^{n-1}(u) (f(u))'
                fac = base_e if n == 2 else f'{fname}^{{{n - 1}}}{_paren(u_e)}'
                d = _d_mul(str(n), fac, base_d)
        exprs.append(e)
        derivs.append(d)
    # product rule over units
    total = [_d_mul(*[derivs[j] if j == i else exprs[j]
                      for j in range(len(units))])
             for i in range(len(units))]
    return _d_mul(*exprs), _d_add(*total)


def _prod_diff(syms, notation, var):
    """Product rule over a bare list of factor symbols; returns
    (expr_latex, derivative_latex)."""
    # a function argument captures rightward, so `\\sin x \\int e^x dx`
    # hands this walk the factor list [x, \\int, e^x, dx] — same refusal
    _refuse_integral_factor(list(syms), notation)
    exprs, derivs = [], []
    for s in syms:
        e, d = _diff(s, notation, var)
        exprs.append(e)
        derivs.append(d)
    total = [_d_mul(*[derivs[j] if j == i else exprs[j]
                      for j in range(len(syms))])
             for i in range(len(syms))]
    return _d_mul(*exprs), _d_add(*total)


def _is_func_symbol(sym, notation):
    return (isinstance(sym, Symbol) and notation.get(sym) is None
            and sym.name in _DERIV_TABLE)


def _diff_func_power(sym, notation):
    """\\sin^{n}-style factor usable by the differentiator, or None."""
    fp = _func_power(sym, notation)
    if fp is None:
        return None
    fname, power = fp
    if fname not in _DERIV_TABLE or power is None:
        return None
    try:
        _index_power(power, notation)
    except NotInFragment:
        return None
    return fname, power


def _diff_power(f, notation, var):
    sub, sup_l, power, sup_r = f.args[1]
    if sub is not None or sup_l is not None or sup_r is not None:
        raise PrimitiveError('cannot differentiate subscripted symbol')
    base = f.args[0]
    u_e, u_d = _diff(base, notation, var)
    if power is None:
        return u_e, u_d
    p_e, p_d = _diff(power, notation, var)
    try:
        n = _index_power(power, notation)
        p_e = str(n)
    except NotInFragment:
        n = None
    base_s = f'{{{_paren(u_e) if _is_sum_str(u_e) else u_e}}}'
    expr = f'{base_s}^{{{p_e}}}'
    if p_d == '0':
        # u^p with constant p
        if u_d == '0':
            return expr, '0'
        if n is not None:
            if n - 1 == 1:
                return expr, _d_mul(p_e, base_s, u_d)
            return expr, _d_mul(p_e, f'{base_s}^{{{n - 1}}}', u_d)
        new_exp = f'{p_e} - 1'
        return expr, _d_mul(p_e, f'{base_s}^{{{_paren(new_exp)}}}', u_d)
    if u_d == '0':
        # a^p(x): a^p ln(a) p'
        if u_e == 'e':
            return expr, _d_mul(f'e^{{{p_e}}}', p_d)
        return expr, _d_mul(expr, f'\\ln{_paren(u_e)}', p_d)
    # general u^p: u^p (p' ln u + p u'/u)
    inner = _d_add(_d_mul(p_d, f'\\ln{_paren(u_e)}'),
                   _d_frac(_d_mul(p_e, u_d), u_e))
    return expr, _d_mul(expr, _paren(inner))


def _written_denominator_base(expr):
    """The base the INPUT wrote its denominator with, or None.

    `\\frac{x}{(x^2+1)^3}` gives `x^2+1`. Deliberately a READING of the
    input, never a discovery: the base is not searched for, so nothing
    here is the general `factor` the primitives layer does not have.
    Monomial denominators return None — `x^2` is already both canonical
    and the shorter spelling, so re-presenting it as `(x)^2` is a loss."""
    try:
        sym, notation = parse_latex(expr)
    except PrimitiveError:
        return None
    f = notation.get(sym)
    if f is None or f.sym.name not in FRAC_NAMES or len(f.args) != 2:
        return None
    den = _peel_wrappers(f.args[1], notation)
    index = notation.getf(den, Notation.INDEX)
    if index is not None:
        den = _peel_wrappers(index.args[0], notation)
    inner = notation.get(den)
    if inner is None or inner.sym != Notation.S_LIST:
        return None
    return write_latex(den, notation)


def _peel_wrappers(sym, notation):
    """Drop grouping wrappers, keeping bracket OPERATORS intact."""
    for _ in range(8):
        g = notation.vgetf(sym, [Notation.GROUP, Notation.V_GROUP])
        if g is None or Notation.is_semantic_bracket(g):
            break
        sym = g.args[0]
    return sym


def _refactor_denominator(expr, result):
    """Re-spell a canonical derivative denominator as a power of the base
    the input wrote, or return the result unchanged.

    The quotient rule KNOWS the denominator is a power of the one it was
    handed; canonicalizing expands that away, so `d/dx x/(x^2+1)^3`
    printed a degree-8 polynomial where the textbook keeps `(x^2+1)^4`.
    This runs AFTER canonicalization, so every cancellation has already
    happened correctly and only the SPELLING of the surviving denominator
    changes — `d/dx x^2/x` still returns 1, not a fraction.

    The re-spelling is admitted only on an EXACT algebraic identity
    (`base**k == den` as sparse polynomials, no sampling), and the
    finished result is still independently re-checked against the source
    by the central-difference oracle."""
    base_latex = _written_denominator_base(expr)
    if base_latex is None:
        return result
    try:
        rsym, rnot = parse_latex(result)
    except PrimitiveError:
        return result
    rf_node = rnot.get(rsym)
    if rf_node is None or rf_node.sym.name not in FRAC_NAMES \
            or len(rf_node.args) != 2:
        return result
    try:
        base_rf = to_ratfunc(*parse_latex(base_latex))
        den_rf = to_ratfunc(rf_node.args[1], rnot)
    except (PrimitiveError, NotInFragment, ZeroDivisionError):
        return result
    if not (base_rf.den.is_const() and den_rf.den.is_const()):
        return result
    base, den = base_rf.num, den_rf.num
    base_deg, den_deg = base.degree(), den.degree()
    if base_deg <= 0 or den_deg <= 0 or den_deg % base_deg:
        return result
    k = den_deg // base_deg
    if k < 2:
        return result                     # nothing compressed
    try:
        if not (base ** k == den):
            return result
    except (ArithmeticError, TypeError):
        return result
    # the parser wraps each \frac argument in a transparent group; writing
    # that node directly would nest it inside the braces added below
    num_latex = write_latex(_peel_wrappers(rf_node.args[0], rnot), rnot)
    candidate = f'\\frac{{{num_latex}}}{{\\left({base_latex}\\right)^{{{k}}}}}'
    try:
        csym, cnot = parse_latex(candidate)
    except PrimitiveError:
        return result
    return write_latex(csym, cnot)


def _diff_definite(args, expr, var, parts):
    """The FTC bound rule as a differentiate branch: for a top-level
    ``\\int_{a(x)}^{b(x)} f(t) dt`` build ``f(b) b' - f(a) a'``.

    The integrand must not depend on ``var`` — differentiation under
    the integral sign is a different, unbuilt move and is refused,
    never approximated.  The check leg (`_ftc_derivative_check`)
    evaluates the integral as a function of ``var`` by quadrature and
    central-differences it, sharing only the structure READER with this
    construction.  Continuity of the integrand between the bounds is
    recorded, not proved."""
    t, integrand, lower, upper = parts
    if var == t:
        return _error(
            'differentiate', args,
            f'{var!r} is the integration variable, bound inside the '
            'integral; the definite integral does not depend on it')
    try:
        fs_, fn_ = parse_latex(integrand)
        ls, ln = parse_latex(lower)
        us, un = parse_latex(upper)
    except PrimitiveError as e:
        return _error('differentiate', args, f'malformed integral: {e}')
    if t in (free_symbols(ls, ln) | free_symbols(us, un)):
        return _error(
            'differentiate', args,
            f'a bound of the integral contains the integration variable '
            f'{t!r}')
    integrand_free = free_symbols(fs_, fn_)
    if var in (integrand_free - {t}):
        return _error(
            'differentiate', args,
            f'the integrand depends on {var!r}; differentiation under '
            'the integral sign is not in the rule set — only the bounds '
            'may carry the variable')
    from tactics import core as core_tactics
    pieces = []
    for bound_latex, bsym, bnot in ((upper, us, un), (lower, ls, ln)):
        try:
            _, bd = _diff(bsym, bnot, var)
        except PrimitiveError as e:
            return _error('differentiate', args,
                          f'cannot differentiate the bound '
                          f'{bound_latex!r}: {e}')
        if t in integrand_free:
            sub = core_tactics.substitute(integrand, t, bound_latex)
            if not sub.get('ok'):
                return _error('differentiate', args,
                              f'cannot substitute the bound '
                              f'{bound_latex!r}: '
                              + sub.get('error', 'unknown error'))
            f_at = sub['result']
        else:
            f_at = integrand
        pieces.append((f_at, bd))
    (f_up, up_d), (f_lo, lo_d) = pieces
    deriv = _d_add(_d_mul(f_up, up_d), _d_neg(_d_mul(f_lo, lo_d)))
    result = canonical_or_same(deriv)
    assumptions = [{
        'text': f'{integrand} is continuous between {lower} and {upper}',
        'display': f'${integrand}$ is continuous between ${lower}$ and '
                   f'${upper}$'}]
    cleanup_check = None
    cleanup = core_tactics.expand(result)
    if cleanup.get('ok') and cleanup.get('check', {}).get('status') \
            in ('agree', 'domain-differs'):
        result = cleanup['result']
        assumptions.extend(cleanup.get('assumptions', []))
        cleanup_check = cleanup['check']
    try:
        parse_latex(result)
    except PrimitiveError as e:
        return _error('differentiate', args,
                      f'internal: unparseable derivative: {e}')
    rec = _result('differentiate', args, args['expr'], result,
                  assumptions=assumptions,
                  extra={'method': 'ftc', 'integrand': integrand,
                         'lower': lower, 'upper': upper})
    ftc_check = _ftc_derivative_check(expr, result, var)
    if ftc_check.get('status') == 'agree' and cleanup_check \
            and cleanup_check.get('status') == 'domain-differs':
        rec['check'] = dict(cleanup_check)
        rec['check']['derivative_samples'] = ftc_check.get('samples')
    else:
        rec['check'] = ftc_check
    return rec


def differentiate(expr, var):
    """d/d(var) with ~20 mechanical rules; canonicalizes rational results.

    Accepts the Leibniz operator spelling (``\\frac{d}{d x} <expr>`` or
    ``\\frac{d <expr>}{d x}``), read at this boundary only and never
    stored as a node, and closes a variable-bound definite integral
    through the bound rule of the Fundamental Theorem of Calculus."""
    args = {'expr': expr, 'var': var}
    work = expr
    op_parts = derivative_operator_parts(expr)
    if op_parts is not None:
        op_var, operand = op_parts
        if var and var != op_var:
            return _error(
                'differentiate', args,
                f'the expression carries its own operator d/d{op_var}; '
                f'asked to differentiate with respect to {var!r}')
        var = op_var
        args = {'expr': expr, 'var': var}
        work = operand
    try:
        sym, notation = parse_latex(work)
    except PrimitiveError as e:
        return _error('differentiate', args, str(e))
    parts = definite_integral_parts(work)
    if parts is not None:
        return _diff_definite(args, work, var, parts)
    # fast exact path for the rational fragment — guarded away from any
    # integral-bearing spelling (see _INT_HEADS)
    if not any(h in work for h in _INT_HEADS):
        try:
            rf = to_ratfunc(sym, notation)
            dnum = (rf.num.derivative(var) * rf.den
                    - rf.num * rf.den.derivative(var))
            drf = RatFunc(dnum, rf.den * rf.den)
            out_n = Notation()
            result = write_latex(ratfunc_to_notation(drf, out_n), out_n)
            extra = {'method': 'polyrat'}
            refactored = _refactor_denominator(work, result)
            if refactored != result:
                result = refactored
                extra['denominator'] = 'as written'
            rec = _result('differentiate', args, expr, result, extra=extra)
            rec['check'] = _derivative_check(work, result, var)
            return rec
        except (NotInFragment, ZeroDivisionError):
            pass
    try:
        _, deriv = _diff(sym, notation, var)
    except PrimitiveError as e:
        return _error('differentiate', args, str(e))
    result = canonical_or_same(deriv)
    assumptions = []
    cleanup_check = None
    # The rule builder deliberately favors local, obviously-correct formulas;
    # quotient/product chains can therefore contain 0/16 debris and layers of
    # transparent grouping.  Feed that formula through the same checked
    # canonical core an agent would call next.  The final derivative checker
    # still independently tests the cleaned result against the source.
    from tactics import core as core_tactics
    cleanup = core_tactics.expand(result)
    if cleanup.get('ok') and cleanup.get('check', {}).get('status') \
            in ('agree', 'domain-differs'):
        result = cleanup['result']
        assumptions = cleanup.get('assumptions', [])
        cleanup_check = cleanup['check']
    try:
        parse_latex(result)
    except PrimitiveError as e:
        return _error('differentiate', args,
                      f'internal: unparseable derivative: {e}')
    extra = {'method': 'rules'}
    if cleanup_check is not None:
        extra['cleanup'] = 'expand'
    refactored = _refactor_denominator(work, result)
    if refactored != result:
        result = refactored
        extra['denominator'] = 'as written'
    rec = _result('differentiate', args, expr, result,
                  assumptions=assumptions, extra=extra)
    derivative_check = _derivative_check(work, result, var)
    if derivative_check.get('status') == 'agree' and cleanup_check \
            and cleanup_check.get('status') == 'domain-differs':
        # Canonical cleanup may expose a wider written domain after dropping
        # zero-multiplied log/root atoms.  Keep that visible instead of
        # laundering the derivative into an unconditional green step.
        rec['check'] = dict(cleanup_check)
        rec['check']['derivative_samples'] = derivative_check.get('samples')
    else:
        rec['check'] = derivative_check
    return rec


def _derivative_check(expr, deriv, var, samples=8, seed=20260705):
    """Central-difference spot check: f'(x) ~ (f(x+h)-f(x-h))/2h."""
    try:
        s1, n1 = parse_latex(expr)
        s2, n2 = parse_latex(deriv)
    except PrimitiveError as e:
        return {'status': 'skipped', 'reason': str(e)}
    variables = free_symbols(s1, n1) | free_symbols(s2, n2) | {var}
    rng = random.Random(seed)
    h = 1e-5
    agreed = 0
    tried = 0
    while agreed < samples and tried < samples * 10:
        tried += 1
        env = _sample_point(variables, rng)
        try:
            d_sym = numeric_eval(s2, n2, env)
            f_vals = []
            for step in (h, -h, h / 2, -h / 2):
                env_s = dict(env)
                env_s[var] = env[var] + step
                f_vals.append(numeric_eval(s1, n1, env_s))
        except (EvalError, ZeroDivisionError, ValueError, OverflowError):
            continue
        if isinstance(d_sym, list) or any(isinstance(v, list)
                                          for v in f_vals):
            continue   # matrix-valued: central differences not supported
        f_p, f_m, f_p2, f_m2 = f_vals
        d_h = (f_p - f_m) / (2 * h)
        d_h2 = (f_p2 - f_m2) / h
        # Richardson extrapolation kills the O(h^2) truncation term;
        # |d_h - d_h2| estimates the truncation error, which explodes near
        # a singularity of f - there the central difference itself is
        # wrong, and a non-converged estimate is oracle ignorance, never
        # a counterexample
        d_num = (4 * d_h2 - d_h) / 3
        err_est = abs(d_h - d_h2) / 3
        scale = max(1.0, abs(d_sym), abs(d_num))
        if abs(d_sym - d_num) / scale > 1e-4:
            if abs(d_sym - d_num) <= 16 * err_est:
                continue   # numeric estimate has not converged: skip point
            return {'status': 'disagree', 'point': env,
                    'symbolic': d_sym, 'numeric': d_num}
        agreed += 1
    if agreed == 0:
        return {'status': 'skipped', 'reason': 'no evaluable sample points'}
    return {'status': 'agree', 'samples': agreed,
            'method': 'central-difference'}


class _DomainBreak(Exception):
    def __init__(self, node):
        super().__init__(f'domain break at {node!r}')
        self.node = node


def _ftc_derivative_check(expr, result, var, samples=6, seed=20260803,
                          panels=64, tol=1e-4):
    """Independent leg for d/d{var} of a definite integral: quadrature
    (composite Simpson, Richardson-extrapolated) evaluates the integral
    as a FUNCTION of {var}; a central difference differentiates that
    function; the proposed symbolic derivative must match.

    Shares only the structure READER (`definite_integral_parts`) with
    the symbolic leg: that leg substitutes bounds and composes Leibniz
    terms, this leg never sees them — it only integrates and
    differences.  Per the evidence rule for accusations, a gap must
    clear this leg's own error estimate (finite-difference truncation
    plus quadrature convergence) before it may say `disagree`; anything
    closer is an undecided point, never a counterexample.  An
    x-dependent domain break inside the swept bounds is the FTC's own
    hypothesis failing and is reported with its witness point."""
    parts = definite_integral_parts(expr)
    if parts is None:
        return {'status': 'skipped', 'reason': 'not a definite integral'}
    t, integrand, lower, upper = parts
    try:
        fs, fn = parse_latex(integrand)
        ls, ln = parse_latex(lower)
        us, un = parse_latex(upper)
        rs, rn = parse_latex(result)
    except PrimitiveError as e:
        return {'status': 'skipped', 'reason': str(e)}
    params = (free_symbols(ls, ln) | free_symbols(us, un)
              | free_symbols(rs, rn) | {var}) - {t}

    def integral_at(env, xv):
        e = dict(env)
        e[var] = xv
        a = numeric_eval(ls, ln, e)
        b = numeric_eval(us, un, e)
        if isinstance(a, list) or isinstance(b, list) \
                or not (math.isfinite(a) and math.isfinite(b)):
            raise EvalError('bounds are not finite')
        coarse, bad = _simpson_panels(fs, fn, t, a, b, e, panels)
        if bad is not None:
            raise _DomainBreak(bad)
        fine, bad = _simpson_panels(fs, fn, t, a, b, e, panels * 2)
        if bad is not None:
            raise _DomainBreak(bad)
        if coarse is None or fine is None:
            raise EvalError('quadrature holds no evidence')
        # Simpson is O(h^4); Richardson leaves O(h^6) and the residual
        # difference estimates the coarse error
        return (16 * fine - coarse) / 15.0, abs(fine - coarse) / 15.0

    rng = random.Random(seed)
    h = 1e-2
    agreed = 0
    tried = 0
    while agreed < samples and tried < samples * 8:
        tried += 1
        env = _sample_point(params, rng)
        # quadrature interval length grows with the bound spelling
        # (x^2 at |x|=12 already sweeps [0,144]); keep sample points
        # modest so Simpson converges and undecided points stay rare
        env = {k: v / 4 for k, v in env.items()}
        try:
            d_sym = numeric_eval(rs, rn, env)
        except (EvalError, ValueError, ZeroDivisionError, OverflowError):
            continue
        if isinstance(d_sym, list) or not math.isfinite(d_sym):
            continue
        try:
            gp, e1 = integral_at(env, env[var] + h)
            gm, e2 = integral_at(env, env[var] - h)
            gp2, e3 = integral_at(env, env[var] + h / 2)
            gm2, e4 = integral_at(env, env[var] - h / 2)
        except _DomainBreak as brk:
            return {'status': 'disagree', 'point': {t: brk.node},
                    'reason': f'integrand is not evaluable at '
                              f'{t} = {brk.node:.6g} inside the swept '
                              'bounds; the integral is improper there'}
        except (EvalError, ValueError, ZeroDivisionError, OverflowError):
            continue
        d_h = (gp - gm) / (2 * h)
        d_h2 = (gp2 - gm2) / h
        d_num = (4 * d_h2 - d_h) / 3
        err_est = abs(d_h - d_h2) / 3 + (e1 + e2 + e3 + e4) / h
        scale = max(1.0, abs(d_sym), abs(d_num))
        if abs(d_sym - d_num) / scale > tol:
            if abs(d_sym - d_num) <= 16 * err_est:
                continue   # estimate has not converged: undecided point
            return {'status': 'disagree', 'point': env,
                    'symbolic': d_sym, 'numeric': d_num}
        agreed += 1
    if agreed == 0:
        return {'status': 'skipped', 'reason': 'no evaluable sample points'}
    return {'status': 'agree', 'samples': agreed,
            'method': 'quadrature central-difference'}
