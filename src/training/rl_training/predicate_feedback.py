"""Explain one *existing* probe predicate call. Never evaluate source or re-run a clause."""
import ast
from functools import lru_cache
import inspect
import sys
import textwrap

import numpy as np


def final_placement_body(state):
    """Exact semantic subject of the only remaining *observed* positive placement clause.

    An unknown expression, short circuit or dynamic object binding isn't evidence
    for spending the last calls. In particular, don't match the receptacle name.
    """
    facts = state.get('predicate_feedback', {})
    if (facts.get('scope') != 'native_return' or facts.get('unobserved') != [] or facts.get('omitted')
            or len(facts.get('unmet', ())) != 1):
        return None
    try:
        call = ast.parse(facts['unmet'][0], mode='eval').body
    except (SyntaxError, ValueError):
        return None  # e.g. truncated native diagnostic
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name) and call.func.value.id == 'OU'
            and call.func.attr in {'obj_inside_of', 'check_obj_in_receptacle'}):
        return None
    subject = (call.args[1] if len(call.args) > 1 else
               next((k.value for k in call.keywords if k.arg == 'obj_name'), None))
    if isinstance(subject, ast.Constant) and isinstance(subject.value, str):
        return state.get('task_semantics', {}).get('objects', {}).get(subject.value)
    return None


@lru_cache(maxsize=128)
def _layout(code):
    try:
        lines, start = inspect.getsourcelines(code)
        tree = ast.parse(textwrap.dedent(''.join(lines)))
    except (OSError, TypeError, SyntaxError):
        return None
    returns = [n.value for n in ast.walk(tree) if isinstance(n, ast.Return)]
    if len(returns) != 1 or returns[0] is None:
        return None  # Multiple exit paths: do not attribute a particular failure.
    expr = returns[0]
    clauses = expr.values if isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.And) else [expr]
    # Match only an unambiguous, direct Python call site. In particular, two
    # calls with the same name on the same line must not share the first result.
    sites = {}
    for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call)):
        name = getattr(call.func, 'attr', None) or getattr(call.func, 'id', None)
        for line in range(call.lineno, call.end_lineno + 1):
            key = (start + line - 1, name)
            sites[key] = None if key in sites else call
    return clauses, sites


def observe_success(env):
    """Measure the native verdict once, observing only on the current probe thread."""
    native = getattr(env, 'native', env)
    code = getattr(native._check_success, '__code__', None)
    layout = _layout(code) if code is not None else None
    if not layout or sys.getprofile() is not None:
        return bool(env._check_success()), {'scope': 'native_verdict_only'}
    clauses, sites = layout
    locals_seen, calls = {}, {}

    def watch(frame, event, value):
        if event != 'return':
            return
        if frame.f_code is code:
            locals_seen.update((k, bool(v)) for k, v in frame.f_locals.items()
                               if isinstance(v, (bool, np.bool_)))
        elif frame.f_back is not None and frame.f_back.f_code is code and isinstance(value, (bool, np.bool_)):
            node = sites.get((frame.f_back.f_lineno, frame.f_code.co_name))
            if node is not None:
                calls[node] = bool(value)

    sys.setprofile(watch)
    try:
        verdict = bool(env._check_success())
    finally:
        sys.setprofile(None)
    evidence = {'scope': 'native_return', 'satisfied': [], 'unmet': [], 'unobserved': []}
    for clause in clauses[:16]:
        negated = isinstance(clause, ast.UnaryOp) and isinstance(clause.op, ast.Not)
        leaf = clause.operand if negated else clause
        seen = locals_seen.get(leaf.id) if isinstance(leaf, ast.Name) else calls.get(leaf)
        result = verdict if len(clauses) == 1 else (None if seen is None else seen != negated)
        evidence['unobserved' if result is None else 'satisfied' if result else 'unmet'].append(ast.unparse(clause)[:200])
    if len(clauses) > 16:
        evidence['omitted'] = len(clauses) - 16
    return verdict, evidence
