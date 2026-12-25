"""The type stubs against the module that they describe."""

import ast
import inspect
import pathlib
import sys

import yothon as yo
import yothon.lang as yl
from yothon import _yo

STUB = pathlib.Path(yo.__file__).with_name("_yo.pyi")
TREE = ast.parse(STUB.read_text())

#: Names that only the stub has, to describe types.
TYPES = {"_Num", "_Operand", "_Shape", "_Axis", "_Data", "_Other", "_At", "_Monoid", "_Block", "_Elem"}


def names(body):
    """Returns the definitions of a module or class in the stub by name."""
    out = {}
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            out[node.name] = node
        elif isinstance(node, ast.AnnAssign):
            out[node.target.id] = node

    return out


def text(default):
    """Returns a default as `repr` writes it."""
    try:
        return repr(ast.literal_eval(default))
    except ValueError:
        return ast.unparse(default)


def parameters(args):
    """Returns names, kinds and defaults, as `inspect` has them."""
    last = [*args.posonlyargs, *args.args]
    first = len(last) - len(args.defaults)
    defaults = [None] * first + [text(d) for d in args.defaults]
    out = [(a.arg, d) for a, d in zip(last, defaults)]
    if args.vararg:
        out.append(("*" + args.vararg.arg, None))
    out += [(a.arg, d and text(d)) for a, d in zip(args.kwonlyargs, args.kw_defaults)]
    if args.kwarg:
        out.append(("**" + args.kwarg.arg, None))

    return out


def signature(function):
    star = {inspect.Parameter.VAR_POSITIONAL: "*", inspect.Parameter.VAR_KEYWORD: "**"}

    return [
        (star.get(p.kind, "") + p.name, None if p.default is p.empty else repr(p.default))
        for p in inspect.signature(function).parameters.values()
    ]


def test_the_module_has_the_names_of_the_stub():
    stub = set(names(TREE.body)) - TYPES
    module = {n for n in vars(_yo) if not (n.startswith("__") and n.endswith("__"))}

    assert stub == module, stub ^ module


def test_functions_have_the_parameters_of_the_stub():
    for name, node in names(TREE.body).items():
        # The overloads of `kernel` differ in the default.
        if isinstance(node, ast.FunctionDef) and name != "kernel":
            assert parameters(node.args) == signature(getattr(_yo, name)), name


def test_classes_have_the_members_of_the_stub():
    for name, node in names(TREE.body).items():
        if not isinstance(node, ast.ClassDef) or name in TYPES:
            continue

        cls = getattr(_yo, name)
        stub = names(node.body)
        public = {n for n in vars(cls) if not n.startswith("_")}
        assert {n for n in stub if not n.startswith("_")} == public, name

        for member, inner in stub.items():
            if name == "Kernel" and member in ("__name__", "__wrapped__"):
                continue
            # Python shows it since version 3.12.
            if member == "__buffer__" and sys.version_info < (3, 12):
                continue

            assert hasattr(cls, member), f"{name}.{member}"

            plain = isinstance(inner, ast.FunctionDef) and not inner.decorator_list
            if plain and not member.startswith("__"):
                expect = parameters(inner.args)
                assert expect == signature(getattr(cls, member)), f"{name}.{member}"


def test_the_language_gives_all_functions():
    native = {n for n in names(TREE.body) if not n.startswith("_")}
    host = set(yo.__all__) - {"lang", "min", "max"} | {"Untraceable", "Undefined"}

    assert set(yl.__all__) == (native - host) | {"func"}


def test_everything_is_documented():
    for module in (yo, yl):
        for name in module.__all__:
            thing = getattr(module, name)
            if isinstance(thing, (yl.DType, yl.Contract)):
                continue
            assert inspect.getdoc(thing), name


def test_the_package_is_typed():
    assert STUB.with_name("py.typed").exists()
