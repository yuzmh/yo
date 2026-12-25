"""Rewrites control flow that runs with a kernel.

Python runs the body of a kernel once to compile it, so an ``if`` on a traced value
cannot work: both sides have to become part of the kernel. This module turns the
statements into calls of native functions, which get the blocks as functions. For

    for k in yl.loop(n):
        s = s + a[k]

the kernel runs

    def _yo_body(k, s):
        s = s + a[k]
        return (k, s)

    (k, s) = _yo._for(yl.loop(n), _yo_body, ("k", "s"), 1, (...))

A block takes the variables that it assigns, and returns them. Everything else it sees
as a closure. Statements stay as they are if their blocks cannot be functions, as with
``return``, ``break``, ``continue`` and ``del``: they work for constants, and are an error on
traced values.

The compiler does all this only if a kernel needs it. Line numbers stay the same.
"""

from __future__ import annotations

import ast
import functools
import inspect
import types
from collections.abc import Callable, Iterable
from typing import Any

from yothon import _yo

#: The name of the native module in rewritten code.
_NATIVE = "_yo_flow"

#: What has variables of its own.
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)

#: What has only the variables of its loops for itself.
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)

#: What a block cannot have once it is a function.
_LEAVES = (
    ast.Return,
    ast.Global,
    ast.Nonlocal,
    ast.Delete,
    ast.Yield,
    ast.YieldFrom,
    ast.Await,
)


def rewrite(func: Callable[..., Any]) -> Callable[..., Any]:
    """Returns a function whose control flow works on traced values.

    Without anything to rewrite, or without source code, it is the same function.
    """
    if not isinstance(func, types.FunctionType):
        return func

    # Python gives a function with `__wrapped__` the source of another one.
    plain = types.FunctionType(func.__code__, func.__globals__, closure=func.__closure__)
    try:
        lines, first = inspect.getsourcelines(plain)
        # A block around it takes the indentation.
        inside = lines[0][0].isspace()
        tree = ast.parse("".join(["if 1:\n", *lines] if inside else lines))
    except (OSError, SyntaxError):
        return func

    body = tree.body[0].body if inside else tree.body
    node = body[0] if len(body) == 1 else None
    if not isinstance(node, ast.FunctionDef):
        return func

    rewriter = _Rewriter()
    node.body = rewriter.block(node.body)
    if not rewriter.used:
        return func

    node.decorator_list = []
    node.args.defaults = []
    node.args.kw_defaults = [None] * len(node.args.kwonlyargs)
    _forget_annotations(node)
    code = _compile(node, func, max(first, 1) - 1 - inside)

    # The variables around the original keep their cells, so that later changes show.
    cells = dict(zip(func.__code__.co_freevars, func.__closure__ or ()))
    cells[_NATIVE] = types.CellType(_yo)
    closure = tuple(cells[name] for name in code.co_freevars)

    return _copy(func, code, func.__globals__, closure)


def specialize(func: Callable[..., Any], pairs: Iterable[tuple[Any, Any]]) -> Any:
    """Returns a function that sees types and numbers in the place of type variables.

    The variables of ``def f[T]`` are in cells, and those of ``typing.TypeVar`` mostly
    are global. The function gets its own copy of both.
    """
    picks = {id(var): pick for var, pick in pairs}

    def cell(old: types.CellType) -> types.CellType:
        try:
            pick = picks.get(id(old.cell_contents))
        except ValueError:  # The variable has no value yet.
            return old

        return old if pick is None else types.CellType(pick)

    closure = tuple(cell(c) for c in func.__closure__ or ())
    names = {name: picks.get(id(value), value) for name, value in func.__globals__.items()}

    return _copy(func, func.__code__, names, closure)


def _copy(
    func: Callable[..., Any],
    code: types.CodeType,
    names: dict[str, Any],
    closure: tuple[types.CellType, ...],
) -> Callable[..., Any]:
    """Returns a function like another, with other code and variables."""
    new = types.FunctionType(code, names, func.__name__, func.__defaults__, closure)
    new.__kwdefaults__ = func.__kwdefaults__

    return functools.update_wrapper(new, func)


def func(function: Callable[..., Any]) -> Callable[..., Any]:
    """Lets the control flow of a helper work on traced values.

    A kernel calls its helpers like any Python function, and their operations become
    part of it. Only those with an ``if``, ``while`` or ``yl.loop`` on traced values
    need this decorator, and those with type parameters: ``def f[T](x: T)`` sees the type
    of the argument as ``T``. As with kernels, ``yl.ptr(T)`` and ``yl.Vec(T, N)`` work too.
    """
    new = rewrite(function)
    helper = _yo._helper(function, new)
    if helper is None:
        return new

    @functools.wraps(function)
    def call(*args: Any, **named: Any) -> Any:
        return helper(*args, **named)

    return call


def _forget_annotations(node: ast.FunctionDef) -> None:
    """Removes what would be evaluated again when the function is defined."""
    node.returns = None
    if hasattr(node, "type_params"):
        node.type_params = []

    args = node.args

    for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]:
        if arg is not None:
            arg.annotation = None


def _compile(node: ast.FunctionDef, func: Callable[..., Any], shift: int) -> types.CodeType:
    """Compiles a function so that it finds the same variables around it."""
    # A function around it makes closures of the variables that were some before. In a
    # class, Python adds its name to those such as `__x`, but not if the name is `_`.
    names = ", ".join([*func.__code__.co_freevars, _NATIVE])
    scope = func.__qualname__.split(".")[-2:-1]
    group = scope[0] if scope and scope[0].isidentifier() else "_"

    module = ast.parse(f"def _yo_outer({names}):\n class {group}: pass")
    module.body[0].body[0].body = [node]
    ast.increment_lineno(node, shift)
    ast.fix_missing_locations(module)

    code = compile(module, func.__code__.co_filename, "exec", dont_inherit=True)

    for name in ("_yo_outer", group, node.name):
        parts = (c for c in code.co_consts if isinstance(c, types.CodeType))
        code = next(c for c in parts if c.co_name == name)

    return code


def _arguments(names: Iterable[str]) -> ast.arguments:
    return ast.arguments(
        posonlyargs=[],
        args=[ast.arg(arg=name) for name in names],
        vararg=None,
        kwonlyargs=[],
        kw_defaults=[],
        kwarg=None,
        defaults=[],
    )


def _assigned(nodes: Iterable[ast.AST]) -> list[str]:
    """Returns the variables that statements assign, in the order of the source."""
    out: dict[str, None] = {}

    def visit(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[node.name] = None
        if isinstance(node, _SCOPES):
            return
        if isinstance(node, _COMPREHENSIONS):
            out.update((n.target.id, None) for n in ast.walk(node) if isinstance(n, ast.NamedExpr))
            return

        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            out[node.id] = None
        if isinstance(node, ast.alias):
            out[(node.asname or node.name).split(".")[0]] = None
        if isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            out[node.name] = None
        if isinstance(node, ast.MatchMapping) and node.rest:
            out[node.rest] = None

        for child in ast.iter_child_nodes(node):
            visit(child)

    for node in nodes:
        visit(node)

    return list(out)


def _leaves(nodes: Iterable[ast.AST], in_loop: bool = False) -> bool:
    """Returns whether statements jump out of the block that they are in."""
    for node in nodes:
        if isinstance(node, _LEAVES):
            return True
        if isinstance(node, (ast.Break, ast.Continue)) and not in_loop:
            return True
        if isinstance(node, _SCOPES):
            continue

        if isinstance(node, (ast.For, ast.While)):
            # What follows `else` is no part of the loop.
            if _leaves(node.body, True) or _leaves(node.orelse, in_loop):
                return True
        elif _leaves(ast.iter_child_nodes(node), in_loop):
            return True

    return False


def _name(name: str) -> ast.Name:
    return ast.Name(id=name, ctx=ast.Load())


def _lambda(value: ast.expr) -> ast.Lambda:
    return ast.Lambda(args=_arguments([]), body=value)


def _names(names: list[str]) -> ast.Tuple:
    return ast.Tuple(elts=[ast.Constant(value=n) for n in names], ctx=ast.Load())


class _Rewriter(ast.NodeTransformer):
    """Replaces control flow, from the inside to the outside."""

    def __init__(self) -> None:
        #: Whether anything was replaced.
        self.used = False

    def block(self, body: list[ast.stmt]) -> list[ast.stmt]:
        """Rewrites statements that follow each other."""
        out: list[ast.stmt] = []

        for node in body:
            new = self.visit(node)
            out.extend(new if isinstance(new, list) else [new])

        return out

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
        # Functions do not see the variables of a class around them.
        return node

    def visit_If(self, node: ast.If) -> ast.stmt | list[ast.stmt]:
        names = _assigned([*node.body, *node.orelse])
        leaves = _leaves([*node.body, *node.orelse])
        self.generic_visit(node)
        if leaves:
            return node

        arms = [
            self._function("_yo_then", names, node.body, node),
            self._function("_yo_else", names, node.orelse, node),
        ]
        call = self._call(
            "_if", [node.test, _name("_yo_then"), _name("_yo_else"), _names(names)], names, node
        )

        return [*arms, call]

    def visit_While(self, node: ast.While) -> ast.stmt | list[ast.stmt]:
        names = _assigned(node.body)
        # The body would not see what the test assigns.
        leaves = _leaves(node.body) or node.orelse or self._binds(node.test)
        self.generic_visit(node)
        if leaves:
            return node

        test = self._function("_yo_test", names, [], node)
        test.body = [ast.copy_location(ast.Return(value=node.test), node.test)]
        body = self._function("_yo_body", names, node.body, node)
        call = self._call("_while", [_name("_yo_test"), _name("_yo_body"), _names(names)], names, node)

        return [test, body, call]

    def visit_For(self, node: ast.For) -> ast.stmt | list[ast.stmt]:
        targets = _assigned([node.target])
        names = targets + [n for n in _assigned(node.body) if n not in targets]
        # An element of a list as the target would hide what the loop assigns.
        plain = all(
            isinstance(n, (ast.Name, ast.Tuple, ast.List, ast.expr_context))
            for n in ast.walk(node.target)
        )
        leaves = _leaves(node.body) or node.orelse or not plain
        self.generic_visit(node)
        if leaves:
            return node

        item = ast.Assign(targets=[node.target], value=_name("_yo_item"))
        ast.copy_location(item, node.target)
        body = self._function("_yo_body", names, [item, *node.body], node)
        body.args.args.insert(0, ast.arg(arg="_yo_item"))

        count = ast.Constant(value=len(targets))
        call = self._call("_for", [node.iter, _name("_yo_body"), _names(names), count], names, node)

        return [body, call]

    def visit_IfExp(self, node: ast.IfExp) -> ast.expr:
        self.generic_visit(node)
        if self._binds(node.body, node.orelse):
            return node

        return self._native("_choose", [node.test, _lambda(node.body), _lambda(node.orelse)], node)

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.expr:
        self.generic_visit(node)
        if self._binds(*node.values):
            return node
        name = "_and" if isinstance(node.op, ast.And) else "_or"

        # From the right, so that each side is computed only if it is needed.
        out = node.values[-1]
        for value in reversed(node.values[:-1]):
            out = self._native(name, [_lambda(value), _lambda(out)], node)

        return out

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.expr:
        self.generic_visit(node)
        if not isinstance(node.op, ast.Not):
            return node

        return self._native("_not", [node.operand], node)

    def visit_Compare(self, node: ast.Compare) -> ast.expr:
        """Turns ``a < b < c`` into ``a < b and b < c``, with ``b`` computed once."""
        self.generic_visit(node)
        if len(node.ops) == 1 or self._binds(*node.comparators[1:]):
            return node

        # Each comparison is a function of its two sides. It computes the next side only
        # if it holds, so they are nested from the last to the first.
        out: ast.expr | None = None
        for k in reversed(range(len(node.ops))):
            a, b = f"_yo_{k}", f"_yo_{k + 1}"
            test: ast.expr = ast.Compare(left=_name(a), ops=[node.ops[k]], comparators=[_name(b)])
            if out:
                test = self._native("_and", [_lambda(test), _lambda(out)], node)

            sides = [_name(a) if k else node.left, node.comparators[k]]
            link = ast.Lambda(args=_arguments([a, b]), body=test)
            out = ast.Call(func=link, args=sides, keywords=[])

        return ast.fix_missing_locations(ast.copy_location(out, node))

    def _function(
        self, name: str, names: list[str], body: list[ast.stmt], at: ast.stmt
    ) -> ast.FunctionDef:
        """Returns a function that takes variables, runs a block and returns them."""
        values = ast.Tuple(elts=[_name(n) for n in names], ctx=ast.Load())
        end = ast.copy_location(ast.Return(value=values), body[-1] if body else at)
        out = ast.FunctionDef(
            name=name,
            args=_arguments(names),
            body=[*body, end],
            decorator_list=[],
            returns=None,
        )
        if hasattr(out, "type_params"):
            out.type_params = []

        return ast.copy_location(out, at)

    def _call(self, name: str, args: list[ast.expr], names: list[str], at: ast.stmt) -> ast.stmt:
        """Returns ``names = name(*args, state)``."""
        state = ast.Tuple(
            elts=[
                self._native("_get", [_lambda(_name(n)), ast.Constant(value=n)], at) for n in names
            ],
            ctx=ast.Load(),
        )
        call = self._native(name, [*args, state], at)

        if names:
            stores: list[ast.expr] = [ast.Name(id=n, ctx=ast.Store()) for n in names]
            out: ast.stmt = ast.Assign(targets=[ast.Tuple(elts=stores, ctx=ast.Store())], value=call)
        else:
            out = ast.Expr(value=call)

        return ast.fix_missing_locations(ast.copy_location(out, at))

    def _native(self, name: str, args: list[ast.expr], at: ast.AST) -> ast.Call:
        """Returns a call of a native function."""
        self.used = True
        func = ast.Attribute(value=_name(_NATIVE), attr=name, ctx=ast.Load())
        call = ast.Call(func=func, args=args, keywords=[])

        return ast.fix_missing_locations(ast.copy_location(call, at))

    @staticmethod
    def _binds(*nodes: ast.expr) -> bool:
        """Returns whether expressions assign variables, which a lambda would hide."""
        return bool(_assigned(nodes))
