"""Specialize one Python function to a shape. No user code runs here."""

from __future__ import annotations

import ast
import operator
from collections.abc import Mapping
from dataclasses import dataclass

from .layout import Invalid, Shape, Tensor, Unsupported, axis

Value = int | Shape | list[int] | Tensor
SWAPS = {"transpose", "swapaxes", "swapdims"}
MOVES = {"movedim", "moveaxis"}
FUNCTIONS = SWAPS | MOVES | {"reshape", "permute", "flatten", "unflatten", "squeeze", "unsqueeze"}
ARITHMETIC = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
COMPARISONS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
}


def integer(value: Value) -> int:
    if type(value) is not int:
        raise Unsupported("expected an integer dimension")
    if not -(2**63) <= value < 2**63:
        raise Unsupported("integer outside the signed 64-bit range")
    return value


def tensor(value: Value) -> Tensor:
    if not isinstance(value, Tensor):
        raise Unsupported("expected a tensor")
    return value


def predicate(value: Value) -> bool:
    if not isinstance(value, int):
        raise Unsupported("branches must depend only on dimensions")
    return bool(value)


@dataclass(frozen=True)
class Program:
    source: str
    filename: str
    function: ast.FunctionDef
    aliases: frozenset[str]
    constants: tuple[tuple[str, int], ...]

    @classmethod
    def parse(
        cls,
        source: str,
        name: str,
        filename: str = "<input>",
        *,
        constants: Mapping[str, int] | None = None,
    ) -> Program:
        tree = ast.parse(source, filename)
        compile(tree, filename, "exec")  # scope and syntax checks only
        imports: set[str] = set()
        annotations: set[str] = set()
        functions = {}
        for stmt in tree.body:
            match stmt:
                case ast.Import(names=[ast.alias(name="torch", asname=alias)]):
                    imports.add(alias or "torch")
                case ast.ImportFrom(
                    module="torch", level=0, names=[ast.alias(name="Tensor", asname=None)]
                ):
                    annotations.add("Tensor")
                case ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")]):
                    continue
                case ast.FunctionDef() as fn:
                    if fn.name in functions:
                        raise Unsupported(f"duplicate definition of {fn.name}")
                    if fn.decorator_list or fn.args.defaults or fn.args.kw_defaults:
                        raise Unsupported(f"{fn.name}: decorators and default arguments")
                    functions[fn.name] = fn
                case ast.Expr(value=ast.Constant(value=str())):
                    continue
                case _:
                    raise Unsupported(f"{filename}:{stmt.lineno}: unsupported module statement")
        if name not in functions:
            raise ValueError(f"{filename}: function {name!r} not found")
        function = functions[name]
        args = function.args
        params = args.posonlyargs + args.args
        if not params or args.vararg or args.kwarg or args.kwonlyargs:
            raise Unsupported(f"{name}: expected a tensor followed by positional integers")
        names = [arg.arg for arg in params[1:]]
        values = constants or {}
        if set(names) != values.keys():
            expected = ", ".join(names) or "none"
            raise ValueError(f"{name}: expected integer arguments: {expected}")
        fixed = tuple((key, integer(values[key])) for key in names)
        # A later assignment also makes an earlier read of the same name local.
        bindings = {arg.arg for arg in params} | functions.keys()
        for node in ast.walk(function):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                bindings.add(node.id)
        if imports & (bindings | annotations):
            raise Unsupported("shadowed torch import")
        if "len" in bindings or "len" in imports:
            raise Unsupported("shadowed len")
        return cls(source, filename, function, frozenset(imports), fixed)

    def run(self, shape: Shape) -> Tensor:
        args = self.function.args
        param = (args.posonlyargs + args.args)[0].arg
        frame = Frame(self.aliases, {param: Tensor.input(shape)})
        frame.env.update(self.constants)
        try:
            result = frame.block(self.function.body)
            if result is None:
                raise Unsupported("no tensor returned")
            return result
        except (Unsupported, Invalid) as exc:
            raise type(exc)(f"{self.filename}:{frame.line}: {self.function.name}: {exc}") from exc


@dataclass
class Frame:
    aliases: frozenset[str]
    env: dict[str, Value]
    line: int = 1

    def block(self, statements: list[ast.stmt]) -> Tensor | None:
        for stmt in statements:
            self.line = stmt.lineno
            match stmt:
                case (
                    ast.Assign(targets=[target], value=rhs)
                    | ast.AnnAssign(target=ast.Name() as target, value=ast.expr() as rhs)
                ):
                    self.bind(target, self.read(rhs))
                case ast.If(test=test, body=yes, orelse=no):
                    result = self.block(yes if predicate(self.read(test)) else no)
                    if result is not None:
                        return result
                case ast.Return(value=ast.expr() as value):
                    return tensor(self.read(value))
                case ast.Expr(value=ast.Constant(value=str())) | ast.Pass():
                    continue
                case _:
                    raise Unsupported(f"statement {type(stmt).__name__}")
        return None

    def bind(self, target: ast.expr, value: Value) -> None:
        if isinstance(target, ast.Name):
            self.env[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (tuple, list)):
            if len(target.elts) != len(value):
                raise Unsupported("unpacking length mismatch")
            for item, dim in zip(target.elts, value, strict=True):
                self.bind(item, dim)
        else:
            raise Unsupported("assignment target")

    def read(self, expr: ast.expr) -> Value:
        match expr:
            case ast.Name(id=name) if name in self.env:
                return self.env[name]
            case ast.Constant(value=int() as n):
                return n
            case ast.Tuple(elts=items) | ast.List(elts=items):
                dims = [integer(self.read(item)) for item in items]
                return tuple(dims) if isinstance(expr, ast.Tuple) else dims
            case ast.Attribute(value=base, attr="shape"):
                return tensor(self.read(base)).shape
            case ast.Attribute(value=base, attr="ndim"):
                return len(tensor(self.read(base)).shape)
            case ast.Call(func=ast.Name(id="len"), args=[arg], keywords=[]):
                seq = self.read(arg)
                if not isinstance(seq, (tuple, list)):
                    raise Unsupported("expected a dimension sequence")
                return len(seq)
            case ast.Subscript(value=base, slice=index):
                value = self.read(base)
                if not isinstance(value, (tuple, list)):
                    raise Unsupported("only shape indexing is supported")
                if isinstance(index, ast.Slice):
                    bounds = [
                        None if x is None else integer(self.read(x))
                        for x in (index.lower, index.upper, index.step)
                    ]
                    if bounds[2] == 0:
                        raise Unsupported("zero slice step")
                    return value[slice(*bounds)]
                pos = integer(self.read(index))
                if not -len(value) <= pos < len(value):
                    raise Unsupported("shape index out of range")
                return value[pos]
            case ast.UnaryOp(op=ast.USub(), operand=x):
                return -integer(self.read(x))
            case ast.UnaryOp(op=ast.Not(), operand=x):
                return not predicate(self.read(x))
            case ast.BinOp(left=a, op=op, right=b) if type(op) in ARITHMETIC:
                lhs, rhs = integer(self.read(a)), integer(self.read(b))
                if rhs == 0 and isinstance(op, (ast.Mod, ast.FloorDiv)):
                    raise Unsupported("division by zero")
                return ARITHMETIC[type(op)](lhs, rhs)
            case ast.Compare(left=left, ops=ops, comparators=others):
                prev = self.read(left)
                for cmp, other in zip(ops, others, strict=True):
                    if type(cmp) not in COMPARISONS:
                        raise Unsupported("expected a dimension comparison")
                    following = self.read(other)
                    if (
                        isinstance(cmp, (ast.Eq, ast.NotEq))
                        and isinstance(prev, (tuple, list))
                        and isinstance(following, (tuple, list))
                    ):
                        # torch.Size compares like a tuple, not like a list.
                        holds = (prev == following) == isinstance(cmp, ast.Eq)
                    else:
                        holds = COMPARISONS[type(cmp)](integer(prev), integer(following))
                    if not holds:
                        return False
                    prev = following
                return True
            case ast.BoolOp(op=op, values=terms):
                for item in terms[:-1]:
                    piece = self.read(item)
                    if predicate(piece) == isinstance(op, ast.Or):
                        return piece
                return self.read(terms[-1])
            case ast.Call(func=ast.Attribute() as attr):
                return self.call(expr, attr)
            case _:
                raise Unsupported(f"expression {ast.unparse(expr)!r}")

    def call(self, call: ast.Call, attr: ast.Attribute) -> Value:
        op = attr.attr
        base = attr.value
        module = isinstance(base, ast.Name) and base.id in self.aliases
        if call.keywords and op != "flatten":
            raise Unsupported(f"{op}: use positional arguments")
        params = call.args
        if module:
            if op not in FUNCTIONS or not params:
                raise Unsupported(f"torch.{op}")
            base, *params = params
        x = tensor(self.read(base))
        args: list[Value] = []
        for arg in params:
            if isinstance(arg, ast.Starred):
                expanded = self.read(arg.value)
                if not isinstance(expanded, (tuple, list)):
                    raise Unsupported("expected a sequence of dimensions after *")
                args.extend(expanded)
            else:
                args.append(self.read(arg))
        if op in {"reshape", "view", "permute"}:
            if len(args) == 1 and isinstance(args[0], (tuple, list)):
                dims = tuple(args[0])
            elif not module and args:
                dims = tuple(integer(a) for a in args)
            else:
                raise Unsupported(f"{op}: expected a dimension sequence")
            if op == "permute":
                return x.permute(dims)
            return x.reshape(dims, view=op == "view")
        if op == "unflatten" and len(args) == 2 and isinstance(args[1], (tuple, list)):
            return x.unflatten(integer(args[0]), tuple(args[1]))
        values = tuple(integer(arg) for arg in args)
        if op == "size" and len(values) <= 1:
            return x.shape if not values else x.shape[axis(values[0], len(x.shape))]
        if op in SWAPS and len(values) == 2:
            return x.transpose(*values)
        if op in MOVES and len(values) == 2:
            return x.movedim(*values)
        if op == "unsqueeze" and len(values) == 1:
            return x.unsqueeze(values[0])
        if op == "squeeze" and len(values) <= 1:
            return x.squeeze(*values)
        if op == "contiguous" and not values:
            return x.contiguous()
        if op == "flatten" and len(values) <= 2:
            names = ("start_dim", "end_dim")
            axes = dict(zip(names, values, strict=False))
            for kw in call.keywords:
                if kw.arg not in names or kw.arg in axes:
                    raise Unsupported("invalid flatten arguments")
                axes[kw.arg] = integer(self.read(kw.value))
            return x.flatten(axes.get("start_dim", 0), axes.get("end_dim", -1))
        raise Unsupported(f"unrecognized {op} call")
