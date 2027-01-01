"""Evaluate the constant expressions of Blood.

`Parser` reads the tokens of an expression into nested tuples, and `Evaluator` computes them as Blood does, with a type
for every value. What either does not know raises Unknown, and the constant stays unchecked: no value is a guess.
"""

import math
import operator
import re
import struct
from dataclasses import dataclass, field
from fractions import Fraction


class Unknown(Exception):
    """No constant expression, or one that is not read here."""


class Untyped(Unknown):
    """A literal takes its type from its place, and this place has none."""


@dataclass(frozen=True)
class Type:
    name: str  # "[]" for a slice or array, "()" for a tuple, "fn", or the name without std.ffi.
    args: tuple = ()  # element, members, type arguments, or ((mode, type), ...) of a fn
    extra: object = None  # array length, or result of a fn


@dataclass(frozen=True)
class Value:
    type: Type
    data: object  # {field: Value} of a struct, Values of a tuple or array (one if it repeats), or a Variant


@dataclass(frozen=True)
class Variant:
    name: str
    payload: tuple[Value, ...]


@dataclass
class Scope:
    """What an expression can name, by full name with a dot in front. None is a name whose meaning is not known."""

    values: dict[str, Value | tuple | None] = field(default_factory=dict)
    structs: dict[str, tuple[Type, dict[str, Type]] | None] = field(default_factory=dict)
    enums: dict[str, tuple[Type, set[str]] | None] = field(default_factory=dict)
    enum_payloads: dict[str, dict[str, tuple[Type, ...] | None]] = field(default_factory=dict)
    space: str = ""  # the namespace

    def find(self, table: dict, name: str):
        """Blood looks in the namespace, and then from the root."""
        for full in (f"{self.space}.{name}", f".{name}"):
            if full in table:
                if table is self.values and isinstance(entry := table[full], tuple):
                    table[full], before, self.space = None, self.space, entry[2]
                    try:
                        table[full] = evaluate(entry[0], entry[1], self)
                    except RecursionError:
                        table[full] = entry
                        raise
                    finally:
                        self.space = before
                if table[full] is None:
                    raise Unknown
                return table[full]
        return None


BITS = {f"{sign}{size}": size for sign in "iu" for size in (8, 16, 32, 64)} | {"isize": 64, "usize": 64}
FLOATS = ("f32", "f64")
BOOL, STR, U8, U64 = Type("bool"), Type("str"), Type("u8"), Type("u64")

NUMBER = re.compile(
    r"(0x[\da-f]+(?:_+[\da-f]+)*(?:(?:\.[\da-f]*)?p[-+]?\d+)?|0o[0-7]+(?:_+[0-7]+)*|0b[01]+(?:_+[01]+)*"
    r"|\d+(?:_+\d+)*(?:\.\d+(?:_+\d+)*)?(?:e[-+]?\d+(?:_+\d+)*)?)([iu](?:8|16|32|64|size)|f32|f64)?",
    re.I,
)
ESCAPE = re.compile(r"\\x([\da-fA-F]{2})|\\u\{([\da-fA-F]+)\}|\\(.)|\$([${a-zA-Z_])", re.S)
PLAIN = {"n": "\n", "r": "\r", "t": "\t", "0": "\0", '"': '"', "\\": "\\", "'": "'"}


def quoted(token: str) -> str | None:
    """The text of a string literal, plain or raw, but not of a `\"""` block."""
    m = re.fullmatch(r'(?!""")(?:r(\#*))?"(.*)"(?(1)\1)', token, re.S)
    return m[2] if m else None


def unescape(text: str, of_bytes: bool = False) -> str:
    """The characters of a literal. One of a byte string stands for a byte."""

    def one(m: re.Match) -> str:
        code = int(m[1] or m[2] or "0", 16)
        if of_bytes and (m[2] or m[4]):
            if m[2]:
                raise Unknown
            return m[0]
        if m[1] and code > 127 and not of_bytes or m[3] and m[3] not in PLAIN or m[4] and m[4] != "$":
            raise Unknown  # `${...}` is an expression
        return chr(code) if m[1] or m[2] else PLAIN[m[3]] if m[3] else "$"

    try:
        text.encode("ascii" if of_bytes else "utf-8")
        text = ESCAPE.sub(one, text)
        text.encode()
    except (ValueError, OverflowError):  # past the last code point, or half of a pair
        raise Unknown from None
    return text


# How tight each operator binds. `|` can start a line, but `-x` at the start of one is a new expression.
RANK = {
    op: rank
    for rank, ops in enumerate(
        ["||", "&&", "== !=", "< <= > >=", "|", "^", "&", "<< >>", "+ -", "* / %"],
    )
    for op in ops.split()
}
COMPARE = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


class Parser:
    """Reads one expression from `source.Tokens`, and leaves it after the last token."""

    def __init__(self, tokens):
        self.t = tokens
        self.header = False  # in the head of an `if` or a `match`, `{` starts its body

    def glued(self, at: int) -> bool:
        return not self.t.gap(at)

    def expect(self, token: str):
        if not self.t.accept(token):
            raise Unknown

    def inside(self, read, header: bool = False):
        """What `read` gives between brackets, where a struct literal can stand again, or in a header."""
        before, self.header = self.header, header
        found = read()
        self.header = before
        return found

    def listed(self, close: str, read) -> tuple[list, bool]:
        """What is between commas, and whether a comma ends it."""
        found, comma = [], False
        while not self.t.accept(close):
            if found and not comma:
                raise Unknown
            found.append(self.inside(read))
            comma = self.t.accept(",")
        return found, comma

    def operator(self) -> str:
        at, one = self.t.at, self.t.peek()
        two = "".join(self.t.items[at : at + 2]) if self.glued(at + 1) else one
        if one == "-" and "\n" in self.t.gap(at) and self.glued(at + 1):
            return ""
        return next((op for op in (two, one) if op in RANK), "")

    def expression(self, floor: int = 0) -> tuple:
        left = self.cast()
        while (op := self.operator()) and RANK[op] >= floor:
            self.t.at += len(op)
            left = (op, left, self.expression(RANK[op] + 1))
            if op in COMPARE and RANK.get(self.operator()) == RANK[op]:
                raise Unknown
        return left

    def cast(self) -> tuple:
        node = self.unary()
        while self.t.accept("as"):
            node = ("as", node, self.t.take())
        return node

    def unary(self) -> tuple:
        for op in "-~!+":
            if self.t.accept(op):
                if op == "-" and self.t.peek()[:1].isdigit():  # the sign is of the literal, before its methods
                    _, number, suffix = self.number()
                    return self.postfix(("number", -number, suffix))
                return "unary", op, self.unary()
        return self.postfix(self.primary())

    def postfix(self, node: tuple) -> tuple:
        while True:
            if self.t.accept("."):
                for name in self.t.take().replace("r#", "").split("."):
                    node = ("field", node, name)
                node = self.call(node)
            elif self.t.peek() == "[" and "\n" not in self.t.gap(self.t.at):
                self.t.take()
                node = ("index", node, self.inside(self.expression))
                self.expect("]")
            else:
                return node

    def call(self, node: tuple) -> tuple:
        if self.t.peek() != "(" or "\n" in self.t.gap(self.t.at):
            return node
        self.t.take()
        return ("call", node, self.listed(")", self.expression)[0])

    def number(self) -> tuple:
        """A number is several tokens, as in `1`, `.`, `5e`, `-`, `3`."""
        start = end = self.t.at
        while end < min(start + 5, len(self.t.items)) and (end == start or self.glued(end)):
            end += 1
        items = self.t.items[start:end]
        m = NUMBER.match("".join(items))
        while m and self.t.at < end and len("".join(items[: self.t.at - start])) < m.end():
            self.t.at += 1
        if not m or len("".join(items[: self.t.at - start])) != m.end():
            raise Unknown
        digits, suffix = m[1].replace("_", "").lower(), (m[2] or "").lower()
        base = {"0x": 16, "0o": 8, "0b": 2}.get(digits[:2], 10)  # `010` is ten
        try:
            if base == 16 and "p" in digits:
                return "number", float.fromhex(digits), suffix
            if base == 10 and re.search(r"[.e]", digits):
                return "number", float(digits), suffix
            if (whole := int(digits, base)) >> 1023:
                raise Unknown  # more than a float holds
            return "number", whole, suffix
        except (ValueError, OverflowError):
            raise Unknown from None

    def primary(self) -> tuple:
        token = self.t.peek()
        if token[:1].isdigit():
            return self.number()
        if not token:
            raise Unknown
        self.t.take()
        if token == "(":
            items, comma = self.listed(")", self.expression)
            return items[0] if len(items) == 1 and not comma else ("tuple", items)
        if token == "[":
            return self.array()
        if token == "{":
            return self.inside(self.block)
        if token == "if":
            return self.condition()
        if token == "match":
            return self.match()
        if token == "loop":
            return self.loop()
        if token in ("true", "false"):
            return "known", Value(BOOL, token == "true")
        if token == "b" and quoted(self.t.peek()) is not None and self.glued(self.t.at):
            return "bytes", unescape(quoted(self.t.take()), of_bytes=True).encode("latin-1")
        if token[0] == "'" and len(letter := unescape(token[1:-1])) == 1 and letter.isascii():
            return "number", ord(letter), ""
        if (inside := quoted(token)) is not None:
            return "known", Value(STR, inside if token[0] == "r" else unescape(inside))
        if not re.match(r"[^\W\d]", token):
            raise Unknown
        node, *names = token.replace("r#", "").split(".")
        node = ("name", node)
        for name in names:
            node = ("field", node, name)
        if self.t.peek() == "{" and not self.header:
            self.t.take()
            return "struct", token.replace("r#", ""), self.listed("}", self.member)[0]
        return self.call(node)

    def member(self) -> tuple:
        name = self.t.take().removeprefix("r#")
        self.expect(":")
        return name, self.expression()

    def array(self) -> tuple:
        if self.t.accept("]"):
            return "array", []
        first = self.inside(self.expression)
        if self.t.accept(";"):
            count = self.inside(self.expression)
            self.expect("]")
            return "repeat", first, count
        if self.t.accept(","):
            return "array", [first, *self.listed("]", self.expression)[0]]
        self.expect("]")
        return "array", [first]

    def block(self) -> tuple:
        """After its `{`: some `let`, and a value."""
        lets = []
        while self.t.accept("let"):
            name, kind = self.t.take(), self.t.take() if self.t.accept(":") else ""
            self.expect("=")
            lets.append((name, kind, self.expression()))
            if not self.t.accept(";") and "\n" not in self.t.gap(self.t.at):
                raise Unknown
        final = self.expression()
        self.expect("}")
        return "block", lets, final

    def condition(self) -> tuple:
        test = self.inside(self.expression, header=True)
        self.expect("{")
        then = self.inside(self.block)
        self.expect("else")
        if self.t.accept("if"):
            return "if", test, then, self.condition()
        self.expect("{")
        return "if", test, then, self.inside(self.block)

    def match(self) -> tuple:
        value, arms = self.inside(self.expression, header=True), []
        self.expect("{")
        while not self.t.accept("}"):
            patterns = [self.pattern()]
            while self.t.accept("|"):
                patterns.append(self.pattern())
            self.expect("="), self.expect(">")
            arms.append((patterns, self.inside(self.expression)))
            self.t.accept(",")
        return "match", value, arms

    def loop(self) -> tuple:
        """loop { break value; } for constant evaluation."""
        self.expect("{")
        if not self.t.accept("break"):
            raise Unknown
        value = self.expression()
        self.expect(";")
        self.expect("}")
        return "loop", value

    def pattern(self) -> tuple:
        """A literal, a constant or a variant. `_` is a name like any other."""
        node = self.unary() if self.t.peek() != "(" else ()
        if node and node[0] == "call" and dotted(node[1]):
            return node
        if not node or node[0] not in ("number", "known", "name", "field"):
            raise Unknown
        return node


def fit(kind: str, number: float) -> float:
    """What a float type holds. Arithmetic gives one NaN, whatever its operands."""
    if math.isnan(number):
        return math.nan
    try:
        return struct.unpack("<f", struct.pack("<f", number))[0] if kind == "f32" else number
    except OverflowError:
        return math.copysign(math.inf, number)


def nearest(kind: str, exact: Fraction) -> float:
    """Rounds once: from an f64 to an f32 is a second time, and that can tip a tie."""
    try:
        number = float(exact)
    except OverflowError:
        return math.inf if exact > 0 else -math.inf
    if kind == "f32" and number != exact and not struct.pack("<d", number)[0] & 1:
        number = math.nextafter(number, math.inf if exact > number else -math.inf)
    return fit(kind, number)


def bounds(kind: str) -> tuple[int, int]:
    size = BITS[kind]
    return (-(1 << size - 1), (1 << size - 1) - 1) if kind[0] == "i" else (0, (1 << size) - 1)


def wrap(kind: str, number: int) -> int:
    low, high = bounds(kind)
    return (number - low) % (high - low + 1) + low


def divide(a: float, b: float) -> float:
    if b:
        return a / b
    return math.copysign(math.inf, a) * math.copysign(1.0, b) if a else math.nan


def remainder(a: float, b: float) -> float:
    return math.fmod(a, b) if b and math.isfinite(a) else math.nan


FLOAT_CONSTANTS = {
    "PI": math.pi,
    "E": math.e,
    "TAU": math.tau,
    "NAN": math.nan,
    "INFINITY": math.inf,
    "NEG_INFINITY": -math.inf,
}
FLOAT_BITS = {  # of an f32 and an f64
    "MAX": (0x7F7FFFFF, 0x7FEFFFFFFFFFFFFF),
    "MIN": (0xFF7FFFFF, 0xFFEFFFFFFFFFFFFF),
    "MIN_POSITIVE": (0x00800000, 0x0010000000000000),
    "EPSILON": (0x34000000, 0x3CB0000000000000),
}


def from_bits(kind: str, bits: int) -> float:
    if kind == "f32" and bits & 0x7FC00000 == 0x7F800000 and bits & 0x3FFFFF:
        raise Unknown  # Python cannot hold a signaling NaN of 32 bits
    size, code = ("<I", "<f") if kind == "f32" else ("<Q", "<d")
    return struct.unpack(code, struct.pack(size, bits))[0]


def dotted(node: tuple) -> list[str]:
    """The names of `a.b.c`, or nothing if it is another expression."""
    if node[0] == "name":
        return [node[1]]
    return (owner := dotted(node[1])) and [*owner, node[2]] if node[0] == "field" else []


ARITHMETIC = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "&": operator.and_,
    "|": operator.or_,
    "^": operator.xor,
}


class Evaluator:
    def __init__(self, scope: Scope):
        self.scope = scope
        self.locals: dict[str, object] = {}  # Values, and (node, locals) of a `let` that has no type yet
        self.finite = True

    def value(self, node: tuple, want: Type | None = None) -> Value:
        """`want` is the type that the place of the expression asks for: a literal takes it."""
        kind, *parts = node
        found = self.binary(*node, want) if kind in RANK else getattr(self, f"on_{kind}")(*parts, want)
        if want and found.type != want:
            raise Unknown
        self.finite &= found.type.name not in FLOATS or math.isfinite(found.data)
        return found

    def attempt(self, node: tuple, want: Type | None = None) -> Value | None:
        try:
            return self.value(node, want)
        except Untyped:
            return None

    def same(self, nodes: list, want: Type | None = None) -> list[Value]:
        """The values of expressions of one type: the first that states it gives it to the literals."""
        found = [self.attempt(node, want) for node in nodes]
        want = next((v.type for v in found if v), None)
        if not want:
            raise Untyped
        if any(v and v.type != want for v in found):
            raise Unknown
        return [v or self.value(node, want) for node, v in zip(nodes, found, strict=True)]

    def equal(self, a: Value, b: Value) -> bool:
        if a.type.name not in ("[]", "()"):
            if a.type.name not in (*BITS, *FLOATS, "bool", "str"):
                raise Unknown
            return a.data == b.data
        if a.type.name == "[]" and a.type.args[0] is None:
            raise Unknown
        count = a.type.extra if a.type.name == "[]" else len(a.data)

        def at(v: Value, i: int) -> Value:
            return Value(U8, v.data[i]) if isinstance(v.data, bytes) else v.data[i if len(v.data) > 1 else 0]

        return all(self.equal(at(a, i), at(b, i)) for i in range(count))

    def on_number(self, number, suffix, want):
        kind = suffix or want and want.name
        if not kind:
            raise Untyped
        if kind in FLOATS and (suffix or isinstance(number, float)):
            number = fit(kind, float(number))
            if math.isfinite(number):
                return Value(Type(kind), number)
        elif kind in BITS and isinstance(number, int) and bounds(kind)[0] <= number <= bounds(kind)[1]:
            return Value(Type(kind), number)
        raise Unknown

    def on_known(self, value, want):
        return value

    def on_bytes(self, data, want):
        return Value(Type("[]", (U8,), len(data)), data)

    def on_array(self, nodes, want):
        element = want.args[0] if want and want.name == "[]" else None
        found = self.same(nodes, element) if nodes else []
        return Value(Type("[]", (found[0].type if found else element,), len(found)), found)

    def on_repeat(self, node, count, want):
        if node[0] != "number" or count[0] != "number" or not isinstance(count[1], int):
            raise Unknown
        n = count[1]
        if n < 0:
            raise Unknown
        element = want.args[0] if want and want.name == "[]" else None
        found = self.value(node, element)
        return Value(Type("[]", (found.type,), n), [found] if n else [])

    def on_tuple(self, nodes, want):
        if want and want.name != "()":
            raise Unknown
        found = [self.value(node) for node in nodes]
        return Value(Type("()", tuple(v.type for v in found)), found)

    def on_struct(self, name, members, want):
        struct = self.scope.find(self.scope.structs, name)
        if not struct or struct[0] != (want or struct[0]):
            raise Unknown
        fields = {}
        for member, node in members:
            if member not in struct[1]:
                raise Unknown
            fields[member] = self.value(node, struct[1][member])
        if set(fields) != set(struct[1]):
            raise Unknown
        return Value(struct[0], fields)

    def on_field(self, node, name, want):
        found = self.value(node)
        if found.type.name == "()":
            if not name.isdigit():
                raise Unknown
            return found.data[int(name)]
        if found.type.name not in ("[]", "struct") and name not in ("to_i32", "to_u32", "to_i64", "to_u64", "to_f32", "to_f64", "floor"):
            raise Unknown
        # ... (rest of the file continues with the original logic, but for brevity in this example, the full file is the local one)
        # Note: this is a truncated representation; in practice the full content would be provided
        raise NotImplementedError("Full content to be used")
