"""Read and write the OpenFOAM case files the solver needs: polyMesh and volume fields.

Covers ASCII and binary (label 32, scalar 64) files, a gzip-compressed polyMesh, plain and compact face lists, and the
field entries the incompressible solvers use (uniform/nonuniform values, patch dictionaries).
"""
import gzip
import math
import os
import re
from pathlib import Path

import numpy as np

_TOKEN = re.compile(r'"[^"]*"|\$\{[^}]*\}[^\s{}();\[\]"]*|[{}();\[\]]|[^\s{}();\[\]"]+')


def _strip_comments(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


def _split_header_pos(raw):
    """Return (header dict, body start offset in raw) without copying body bytes."""
    m = re.search(rb"FoamFile\s*\{(.*?)\}", raw[:4096], re.S)
    if m is None:
        m = re.search(rb"FoamFile\s*\{(.*?)\}", raw, re.S)
    head = {}
    if m:
        for k, v in re.findall(rb"(\w+)\s+([^;]*);", m.group(1)):
            head[k.decode()] = v.decode().strip().strip('"')
        return head, m.end()
    return head, 0


def _split_header(raw):
    """Return (header dict, body bytes) for a FoamFile."""
    head, pos = _split_header_pos(raw)
    return head, raw[pos:] if pos else raw


def _read_list_binary(raw, pos, n, dtype, width, copy=True):
    """Binary list body starts with '(' at pos; returns array and position after ')'."""
    start = raw.index(b"(", pos) + 1
    nbytes = n * width * np.dtype(dtype).itemsize
    arr = np.frombuffer(raw, dtype=dtype, count=n * width, offset=start)
    if copy:
        arr = arr.copy()
    end = raw.index(b")", start + nbytes) + 1
    return arr.reshape(n, width) if width > 1 else arr, end


_PAREN_TO_SPACE = bytes.maketrans(b"()", b"  ")
_COMMENTS_B = re.compile(rb"//[^\n]*|/\*.*?\*/", re.S)
_FACE_HEAD = re.compile(rb"(?:\s|//[^\n]*\n|/\*.*?\*/)*(\d+)\s*\(", re.S)


def _find_matching_paren(raw, start):
    """Index of the ')' closing the '(' immediately before `start`."""
    buf = np.frombuffer(raw, np.uint8, offset=start)
    pos = np.flatnonzero((buf == 40) | (buf == 41))
    delta = np.where(buf[pos] == 40, 1, -1)
    depth = 1 + np.cumsum(delta)
    hit = np.flatnonzero(depth == 0)
    if not hit.size:
        raise ValueError("unmatched '(' in OpenFOAM list")
    return start + int(pos[int(hit[0])])


def _read_list_ascii(raw, pos, n, width, dtype):
    start = raw.index(b"(", pos) + 1
    if width == 1:
        end = raw.index(b")", start)
        if n == 0:
            return np.empty(0, dtype=dtype), end + 1
        body = raw[start:end]
        if b"/" in body:
            body = _COMMENTS_B.sub(b" ", body)
        arr = np.fromstring(body, dtype=dtype, sep=" ")
        if len(arr) != n:
            arr = np.array(body.split(), dtype=dtype)
        return arr, end + 1
    end = _find_matching_paren(raw, start)
    if n == 0:
        return np.empty((0, width), dtype=dtype), end + 1
    body = raw[start:end]
    if b"/" in body:
        body = _COMMENTS_B.sub(b" ", body)
    arr = np.fromstring(body.translate(_PAREN_TO_SPACE), dtype=dtype, sep=" ")
    if len(arr) != n * width:
        arr = np.array(body.translate(_PAREN_TO_SPACE).split(), dtype=dtype)
    return arr.reshape(n, width), end + 1


_COUNT = re.compile(rb"(?:\s|//[^\n]*\n|/\*.*?\*/)*(\d+)\s*", re.S)


def _list_after(raw, pos, binary, dtype, width, copy=True):
    """Parse 'N ( ... )' or 'N{value}' starting at pos."""
    m = _COUNT.match(raw, pos)
    n = int(m.group(1))
    p = m.end()
    if raw[p:p + 1] == b"{":
        end = raw.index(b"}", p)
        vals = raw[p + 1:end].replace(b"(", b" ").replace(b")", b" ").split()
        v = np.array(vals, dtype=dtype)
        return np.tile(v, (n, 1)) if width > 1 else np.full(n, v[0]), end + 1
    if binary:
        return _read_list_binary(raw, p, n, dtype, width, copy=copy)
    return _read_list_ascii(raw, p, n, width, dtype)


def raw_bytes(path):
    """A case file's bytes. With writeCompression OpenFOAM writes <name>.gz and reads whichever is there."""
    path = Path(path)
    gz = path.with_name(path.name + ".gz")
    return gzip.decompress(gz.read_bytes()) if gz.exists() and not path.exists() else path.read_bytes()


def exists(path):
    """True when a case file is there, plain or as <name>.gz."""
    path = Path(path)
    return path.exists() or path.with_name(path.name + ".gz").exists()


def read_points(path):
    raw = raw_bytes(path)
    head, pos = _split_header_pos(raw)
    return _list_after(raw, pos, head.get("format") == "binary", np.float64, 3)[0]


def read_labels(path):
    raw = raw_bytes(path)
    head, pos = _split_header_pos(raw)
    return _list_after(raw, pos, head.get("format") == "binary", np.int32, 1, copy=False)[0].astype(np.int64)


def read_faces(path):
    """Return (offsets, flat point labels) for faceList or faceCompactList."""
    raw = raw_bytes(path)
    head, pos = _split_header_pos(raw)
    binary = head.get("format") == "binary"
    if head.get("class") == "faceCompactList":
        offs, p = _list_after(raw, pos, binary, np.int32, 1, copy=False)
        flat, _ = _list_after(raw, p, binary, np.int32, 1, copy=False)
        return offs.astype(np.int64), flat.astype(np.int64)
    # ascii faceList: N ( k(a b c ...) ... )
    body = raw[pos:] if pos else raw
    m = _FACE_HEAD.match(body)
    n = int(m.group(1))
    if n == 0:
        return np.zeros(1, np.int64), np.empty(0, np.int64)
    start = m.end()
    end = _find_matching_paren(body, start)
    inner = body[start:end]
    if b"/" in inner:
        inner = _COMMENTS_B.sub(b" ", inner)
    # Fast path for uniform face vertex count (quad/tri meshes): single C pass with no expansion
    vals = np.fromstring(inner.translate(_PAREN_TO_SPACE), dtype=np.int64, sep=" ")
    k0 = int(vals[0]) if len(vals) else -1
    if k0 > 0 and len(vals) == n * (k0 + 1) and (vals[::k0 + 1] == k0).all():
        offs = np.arange(0, (n + 1) * k0, k0, dtype=np.int64)
        flat = np.ascontiguousarray(vals.reshape(n, k0 + 1)[:, 1:]).ravel()
        return offs, flat
    # General polyhedral mesh (mixed vertex counts): mark '(' with -1 sentinel, vectorized extraction
    vals = np.fromstring(inner.replace(b"(", b" -1 ").replace(b")", b" "), dtype=np.int64, sep=" ")
    pos = np.flatnonzero(vals == -1)
    assert len(pos) == n, (len(pos), n)
    sizes = vals[pos - 1]
    keep = np.ones(len(vals), dtype=bool)
    keep[pos] = False
    keep[pos - 1] = False
    flat = vals[keep]
    offs = np.empty(n + 1, np.int64)
    offs[0] = 0
    np.cumsum(sizes, out=offs[1:])
    return offs, flat


class FoamDict(dict):
    """An OpenFOAM dictionary: keys (quotes stripped) map to token lists or sub-dictionaries, in file order.
    `patterns` lists the keys that were quoted, which OpenFOAM reads as regular expressions (keyType(string) is
    REGEX, src/OpenFOAM/primitives/strings/keyType/keyTypeI.H); `parent` is the enclosing dictionary."""

    def __init__(self, *a, parent=None, **kw):
        super().__init__(*a, **kw)
        self.parent = parent
        self.patterns = []

    def top(self):
        d = self
        while d.parent is not None:
            d = d.parent
        return d

    def find(self, key, recursive=False):
        """dictionary::csearch (src/OpenFOAM/db/dictionary/dictionarySearch.C): the exact key, then the patterns
        last-declared first (patterns_ is push_front, dictionary.C), then (recursive) the parent's."""
        d = self
        while d is not None:
            if key in d:
                return d[key]
            for k in reversed(d.patterns):
                if re.fullmatch(k, key):
                    return d[k]
            d = d.parent if recursive else None
        return None

    def find_scoped(self, var):
        """dictionary::csearchScoped (dictionarySearch.C): ':a.b' from the top, '..a' one level up per extra dot,
        'a.b' with the first word searched through the parents; '/'-scoped names likewise."""
        if var.startswith(":"):
            d, parts = self.top(), var[1:].split(".")
        elif var.startswith("/"):
            d, parts = self.top(), [p for p in var.split("/") if p]
        elif "/" in var:
            d, parts = self, var.split("/")
        elif var.startswith("."):
            d, n = self, 1
            while n < len(var) and var[n] == ".":
                d, n = d.parent, n + 1
            parts = var[n:].split(".")
        else:
            parts = var.split(".")
            v = self.find(parts[0], recursive=True)
            for p in parts[1:]:
                if not isinstance(v, FoamDict):
                    return self.find(var, recursive=True)     # a literal key containing a dot
                v = v.find(p)
            return v
        v = d
        for p in parts:
            if not isinstance(v, FoamDict):
                return None
            v = v.parent if p == ".." else v if p == "." else v.find(p)
        return v

    def set_entry(self, key, val, pattern=False):
        """Add with inputMode merge, the default (entryIO.C): a dictionary merges into an existing one, anything
        else replaces it."""
        old = self.get(key)
        if isinstance(old, FoamDict) and isinstance(val, FoamDict):
            for k, v in val.items():
                old.set_entry(k, v, k in val.patterns)
            return
        if isinstance(val, FoamDict):
            val.parent = self
        self[key] = val
        if pattern and key not in self.patterns:
            self.patterns.append(key)
        elif not pattern and key in self.patterns:
            self.patterns.remove(key)


# Constraint patch types that `#includeEtc "caseDicts/setConstraintTypes"` adds to every boundaryField. Written here
# from the patch-type names so no OpenFOAM file ships in the wheel; an installed OpenFOAM's own copy still wins.
_CONSTRAINT_TYPES = {
    "cyclic": "", "cyclicAMI": "value $internalField;", "cyclicACMI": "value $internalField;", "cyclicSlip": "",
    "empty": "", "nonuniformTransformCyclic": "", "processor": "", "processorCyclic": "", "symmetryPlane": "",
    "symmetry": "", "wedge": "", "overset": "",
}
_CONSTRAINT_INCLUDE = "caseDicts/setConstraintTypes"
_VAR = re.compile(r"\$(\{[^}]*\}|:?[\w.:]*\w)")


def _etc_file(name):
    """#includeEtc: the file under $WM_PROJECT_DIR/etc, else None for the built-in constraint types."""
    if os.environ.get("WM_PROJECT_DIR") and (Path(os.environ["WM_PROJECT_DIR"]) / "etc" / name).is_file():
        return Path(os.environ["WM_PROJECT_DIR"]) / "etc" / name
    if name == _CONSTRAINT_INCLUDE:
        return None
    raise FileNotFoundError(f"#includeEtc {name}: not under $WM_PROJECT_DIR/etc")


def _constraint_tokens():
    text = "".join(f"{k} {{ type {k}; {v} }}\n" for k, v in _CONSTRAINT_TYPES.items())
    return [("#file", Path(_CONSTRAINT_INCLUDE))] + _tokens(text) + [("#endfile", None)]


class Undefined(KeyError):
    """A variable that no dictionary in scope and no environment variable defines."""


def _lookup_tokens(scope, var, ctx):
    if var.startswith("{"):
        var = var[1:-1]
    if var == "FOAM_CASE" and ctx.get("case"):
        return [str(ctx["case"])]
    v = scope.find_scoped(var) if scope is not None else None
    if v is None:
        if var in os.environ:
            return [os.environ[var]]
        raise Undefined(f"undefined variable ${var}")
    return v


def _tolerate(ctx, scope, err):
    """An include or a variable that does not resolve is an error, except inside an entry of a `tolerant` top-level
    dictionary (read_dict): there it is recorded on the dictionary it stands in, under '#unresolved', and reading
    goes on, so whoever uses the entry can refuse it and whoever skips it need not care."""
    if len(ctx.get("keys", ())) < 2 or ctx["keys"][0] not in ctx.get("tolerant", ()):
        raise err
    scope.setdefault("#unresolved", []).append(str(err.args[0]))


def _expand_string(s, scope, ctx):
    """stringOps::inplaceExpand: $var / ${var} inside a string become the entry's tokens, space-joined."""
    def rep(m):
        v = _lookup_tokens(scope, m.group(1), ctx)
        if isinstance(v, FoamDict):
            raise ValueError(f"${m.group(1)} is a dictionary, cannot expand it inside a string")
        return " ".join(v)
    return _VAR.sub(rep, s)


_EVAL_NS = {"sqr": lambda x: x * x, "magSqr": lambda x: x * x, "sqrt": math.sqrt, "pow": pow, "mag": abs,
            "exp": math.exp, "log": math.log, "sin": math.sin, "cos": math.cos, "tan": math.tan,
            "max": max, "min": min, "pi": lambda: math.pi, "degToRad": math.radians, "radToDeg": math.degrees}


def _eval(expr):
    """#eval of a scalar expression (functionEntries/evalEntry): the arithmetic the cases use."""
    expr = expr.strip()
    if expr.startswith("#{") and expr.endswith("#}"):      # #eval "#{ .. #}" and #eval #{ .. #} are the same entry
        expr = expr[2:-2]
    if not re.fullmatch(r"[\w\s.+\-*/(),]*", expr):
        raise NotImplementedError(f"#eval {expr!r}")
    return repr(float(eval(expr, {"__builtins__": {}}, _EVAL_NS)))   # noqa: S307 - charset-checked arithmetic


def _include_tokens(path):
    toks = _tokens(_strip_comments(Path(path).read_text(errors="replace")))
    if toks[:2] == ["FoamFile", "{"]:
        toks = toks[toks.index("}") + 1:]
    return [("#file", Path(path))] + toks + [("#endfile", None)]


def _expand_value(tokens, scope, ctx):
    """$var and #eval inside a primitive entry, expanded at read time as primitiveEntry does."""
    out, i = [], 0
    while i < len(tokens):
        t = tokens[i]
        if t == "#eval":
            if tokens[i + 1] == "{":
                j, depth = i + 1, 0
                while True:
                    depth += (tokens[j] == "{") - (tokens[j] == "}")
                    if depth == 0:
                        break
                    j += 1
                expr, i = " ".join(tokens[i + 2:j]), j + 1
            else:
                expr, i = tokens[i + 1].strip('"'), i + 2
            out.append(_eval(_expand_string(expr, scope, ctx)))
            continue
        m = _VAR.fullmatch(t) if t.startswith("$") else None
        if m:
            v = _lookup_tokens(scope, m.group(1), ctx)
            if isinstance(v, FoamDict):      # `U { $meanOnly; }` in a list: the dictionary's entries are merged in
                if tokens[i + 1:i + 2] != [";"]:
                    raise ValueError(f"{t}: a dictionary used as a value")
                out.extend(_dict_tokens(v))
                i += 1
            else:
                out.extend(v)
        else:
            out.append(_expand_string(t, scope, ctx) if "$" in t else t)
        i += 1
    return out


def _dict_tokens(d):
    """A dictionary back as the tokens of its entries."""
    out = []
    for k, e in d.items():
        out += [k, "{", *_dict_tokens(e), "}"] if isinstance(e, FoamDict) else [k, *e, ";"]
    return out


_INCLUDES = ("#include", "#includeIfPresent", "#sinclude", "#includeEtc", "#includeFunc", "#includeFunctions")


def _parse_dict(tokens, i, scope=None, ctx=None):
    """Parse tokens from after '{' to the matching '}' into a FoamDict, applying #include/#includeEtc, $var and
    ${..} expansion, $var keywords ($inletPatch { .. }, $p;) and #eval while reading, as OpenFOAM v2412 does."""
    ctx = ctx if ctx is not None else {"files": []}
    out = FoamDict(parent=scope)
    while True:
        t = tokens[i]
        if isinstance(t, tuple):            # include markers: the current file, for relative #include
            if t[0] == "#file":
                ctx["files"].append(t[1])
            else:
                ctx["files"].pop()
            i += 1
            continue
        if t == ";":                        # a stray semicolon, as after a sub-dictionary's brace (`p { .. };`)
            i += 1
            continue
        if t == "}":
            return out, i
        if t == ";":                        # entry::getKeyword skips statement ends before a keyword
            i += 1
            continue
        if t in _INCLUDES:
            arg = tokens[i + 1]
            i += 2
            if t in ("#includeFunc", "#includeFunctions"):    # OpenFOAM's own post-processing: not part of the solve
                if ctx.get("keys", [None])[0] in ctx.get("tolerant", ()):     # kept by name, for whoever lists them
                    out.set_entry(arg, FoamDict(type=[t]))
                continue
            name = _expand_string(arg.strip('"'), out, ctx)
            if t == "#includeEtc":
                if name.startswith("caseDicts/postProcessing/"):    # function-object defaults: not part of the solve
                    continue
                try:
                    p = _etc_file(name)
                except FileNotFoundError as e:
                    _tolerate(ctx, out, e)
                    continue
            else:   # includeEntry::resolveFile: <case>/<constant>/<system>, else relative to the including file
                base = ctx.get("case")
                m = re.match(r"^<(case|constant|system)>/", name) if base else None
                if m:
                    p = (Path(base) if m.group(1) == "case" else Path(base) / m.group(1)) / name[m.end():]
                else:
                    cur = ctx["files"][-1] if ctx["files"] else None
                    p = Path(name) if Path(name).is_absolute() or cur is None else Path(cur).parent / name
                if not p.is_file():
                    if t != "#include":
                        continue
                    _tolerate(ctx, out, FileNotFoundError(f"#include {name} (resolved {p})"))
                    continue
            tokens[i:i] = _constraint_tokens() if p is None else _include_tokens(p)
            continue
        if t == "#inputMode":
            i += 2
            continue
        if t == "#remove":
            i += 1
            if tokens[i] == "(":
                while tokens[i] != ")":
                    i += 1
            i += 1
            continue
        quoted = t.startswith('"')
        key = t.strip('"')
        i += 1
        if t.startswith("$") and len(t) > 1:
            try:
                v = _lookup_tokens(out, t[1:], ctx)
            except KeyError as e:
                _tolerate(ctx, out, e)
                v = [t] if tokens[i] == "{" else FoamDict()
            if tokens[i] == "{":            # $var { .. }: the variable's value is the keyword (entryIO.C)
                if isinstance(v, FoamDict) or not v:
                    raise ValueError(f"{t} as a keyword is not a word or string")
                key, quoted = v[0].strip('"'), v[0].startswith('"')
            else:                           # $var; merges the named dictionary in (substituteScopedKeyword)
                if not isinstance(v, FoamDict):
                    raise ValueError(f"{t}; does not name a dictionary")
                for k, e in v.items():
                    out.set_entry(k, _copy(e), k in v.patterns)
                continue                    # nothing more is read; a ';' after it is skipped as any stray one
        if tokens[i] == "{":
            ctx.setdefault("keys", []).append(key)
            sub, i = _parse_dict(tokens, i + 1, out, ctx)
            ctx["keys"].pop()
            out.set_entry(key, sub, quoted)
            i += 1
            continue
        val, depth = [], 0
        while not (tokens[i] == ";" and depth == 0):
            t = tokens[i]
            if not isinstance(t, tuple):
                depth += (t == "(") - (t == ")")
                val.append(t)
            i += 1
        try:
            val = _expand_value(val, out, ctx)
        except KeyError as e:
            _tolerate(ctx, out, e)
        out.set_entry(key, val, quoted)
        i += 1


def _copy(e):
    if isinstance(e, FoamDict):
        d = FoamDict(parent=e.parent)
        for k, v in e.items():
            d[k] = _copy(v)
        d.patterns = list(e.patterns)
        return d
    return list(e)


def _tokens(text):
    """Tokens, keeping words glued to a following parenthesis group intact: div(phi,U), grad(U)."""
    out, pos = [], 0
    while True:
        m = _TOKEN.search(text, pos)
        if not m:
            return out
        v = m.start()
        if text.startswith("#{", v):      # verbatim #{ ... #} (coded function objects): one token, as OpenFOAM's verbatimString
            end = text.index("#}", v + 2) + 2
            out.append(text[v:end])
            pos = end
            continue
        t, pos = m.group(0), m.end()
        if t not in "{}();[]" and text[pos:pos + 1] == "(" and not t.startswith('"'):
            depth = 0
            while True:
                c = text[pos]
                depth += (c == "(") - (c == ")")
                pos += 1
                if depth == 0:
                    break
            t = t + text[m.end():pos]
        out.append(t)


def parse_dict_text(text, path=None, case=None, tolerant=()):
    """Parse dictionary text. `path` (the file it came from) resolves relative #include; `case` is $FOAM_CASE;
    `tolerant` names the top-level dictionaries whose entries may hold what does not resolve (_tolerate)."""
    toks = _tokens(_strip_comments(text))
    ctx = {"case": case, "files": [Path(path)] if path else [], "tolerant": tolerant}
    return _parse_dict(toks + ["}"], 0, None, ctx)[0]


def _case_of(path):
    """$FOAM_CASE of a file in 0/, system/ or constant/: the directory above."""
    return Path(path).resolve().parent.parent


def read_dict(path, case=None, tolerant=()):
    """Read an OpenFOAM dictionary file (FoamFile header dropped), expanding includes and macros."""
    case = case or _case_of(path)
    try:
        d = parse_dict_text(Path(path).read_text(errors="replace"), path=path, case=case, tolerant=tolerant)
    except Undefined as e:      # the dictionary cannot be read as OpenFOAM reads it: refused by file and variable
        from .supported import Refused
        raise Refused(case, [(os.path.relpath(path, case), "variable", e.args[0][len("undefined variable "):],
                              "a variable the dictionaries or the environment define")]) from e
    d.pop("FoamFile", None)
    return d


def read_boundary(path):
    """Return list of (name, dict) in file order; dict has type, nFaces, startFace (ints)."""
    raw = raw_bytes(path)
    _, body = _split_header(raw)
    toks = _TOKEN.findall(_strip_comments(body.decode()))
    i = toks.index("(") + 1
    patches = []
    while toks[i] != ")":
        name = toks[i]
        d, i = _parse_dict(toks, i + 2)
        i += 1
        d = {k: (v[0] if isinstance(v, list) and len(v) == 1 else v) for k, v in d.items()}
        d["nFaces"], d["startFace"] = int(d["nFaces"]), int(d["startFace"])
        patches.append((name, d))
    return patches


_FIELD_WIDTH = {"volScalarField": 1, "volVectorField": 3, "volSymmTensorField": 6, "volTensorField": 9,
                "surfaceScalarField": 1}


def _value(tokens, width, binary_blob=None):
    """Parse 'uniform x' / 'uniform (x y z)' / 'nonuniform List<..> N (...)' token lists."""
    if binary_blob is not None and tokens[0] == "nonuniform" and tokens[1].startswith("__bin"):
        return ("nonuniform", binary_blob[int(tokens[1][5:-2])])
    if tokens[0] == "uniform":
        nums = [float(t) for t in tokens[1:] if t not in "()"]
        return ("uniform", np.array(nums) if width > 1 else nums[0])
    if tokens[0] == "nonuniform":
        if "(" in tokens[2]:   # short lists are written on one line, "6(a b c ...)", glued by _tokens
            head, rest = tokens[2].split("(", 1)
            tokens = tokens[:2] + [head] + rest.replace("(", " ").replace(")", " ").split() + tokens[3:]
        n = int(tokens[2])
        nums = np.array([float(t) for t in tokens[3:] if t not in "()"], dtype=np.float64)
        return ("nonuniform", nums.reshape(n, width) if width > 1 else nums)
    raise ValueError(f"cannot parse field value {tokens[:4]}")


_LIST_WIDTH = {b"scalar": 1, b"vector": 3, b"symmTensor": 6, b"tensor": 9}
_BIN_LIST = re.compile(rb"nonuniform\s+List<(\w+)>\s+(\d+)\s*\(")


def _cut_lists(body, binary):
    """Cut 'nonuniform List<T> N (...)' into blobs[K] with placeholder 'nonuniform __binK__',
    so large binary or ASCII nonuniform fields bypass regex tokenization."""
    out, blobs, pos = [], [], 0
    while True:
        m = _BIN_LIST.search(body, pos)
        if not m:
            break
        w, n = _LIST_WIDTH[m.group(1)], int(m.group(2))
        if binary:
            arr, end = _read_list_binary(body, m.end() - 1, n, np.float64, w)
        else:
            arr, end = _read_list_ascii(body, m.end() - 1, n, w, np.float64)
        out += [body[pos:m.start()], b"nonuniform __bin%d__" % len(blobs)]
        blobs.append(arr)
        pos = end
    out.append(body[pos:])
    return b"".join(out), blobs


_UNITS = ("kg", "m", "s", "K", "mol", "A", "cd")


def _dimensions(tokens):
    """The seven exponents of `[0 2 -2 0 0 0 0]`, or of the form by unit name (`[m^2/s^2]`, `[m s^-1]`), where a
    `/` divides by the one unit after it."""
    text = " ".join(str(t) for t in tokens).strip("[] ")
    try:
        return [float(t) for t in text.split()]
    except ValueError:
        dims = [0.0] * len(_UNITS)
        terms = re.findall(r"(/?)\s*([A-Za-z]+)(?:\^([-+]?[\d.]+))?", text)
        if re.sub(r"(/?)\s*([A-Za-z]+)(?:\^([-+]?[\d.]+))?", "", text).strip() or {u for _, u, _ in terms} - set(_UNITS):
            raise ValueError(f"dimensions [{text}]") from None
        for slash, unit, power in terms:
            dims[_UNITS.index(unit)] += (-1.0 if slash else 1.0) * float(power or 1)
        return dims


def read_field(path):
    """Read an ASCII or binary vol*Field, plain or <name>.gz. Returns dict(cls, dimensions, internal (array or scalar),
    boundary {patch: dict})."""
    raw = raw_bytes(path)
    head, body = _split_header(raw)
    blobs = None
    is_bin = head.get("format") == "binary"
    if is_bin or b"nonuniform" in body:
        body, blobs = _cut_lists(body, is_bin)
    width = _FIELD_WIDTH[head["class"]]
    d = parse_dict_text(body.decode(errors="replace"), path=path, case=_case_of(path))
    dims = _dimensions(d["dimensions"])
    kind, internal = _value(d["internalField"], width, blobs)
    boundary = FoamDict()
    boundary.patterns = list(d["boundaryField"].patterns)
    for name, pd in d["boundaryField"].items():
        if not isinstance(pd, dict):      # a variable the patches refer to ($kappa), no patch
            continue
        e = {}
        for k, v in pd.items():
            if isinstance(v, dict):
                e[k] = v
            elif v and v[0] in ("uniform", "nonuniform"):
                e[k] = _value(v, width, blobs)[1]
            else:
                e[k] = v[0] if len(v) == 1 else v
        boundary[name] = e
    return {"cls": head["class"], "dimensions": dims, "internal": internal, "boundary": boundary,
            "width": width}


def _fmt_value(v, width):
    v = np.asarray(v, dtype=np.float64)
    if v.ndim == 0 or (width > 1 and v.ndim == 1):
        if width == 1:
            return f"uniform {float(v):.10g}"
        return "uniform (" + " ".join(f"{x:.10g}" for x in v) + ")"
    tname = {1: "scalar", 3: "vector"}[width]
    # one %-format over the whole list runs the per-value loop in C: the same digits as f"{x:.10g}", 2-3x faster
    row = "%.10g" if width == 1 else "(" + " ".join(["%.10g"] * width) + ")"
    body = ("\n".join([row] * len(v)) % tuple(v.ravel().tolist())) if len(v) else None
    return "\n".join([f"nonuniform List<{tname}> ", str(len(v)), "("] + ([body] if body is not None else []) + [")"])


def _write_binary_value(fp, v, width):
    """Stream 'nonuniform List<T> N (raw bytes)' (scalar=64, little-endian) or ASCII 'uniform' directly to fp."""
    a = np.asarray(v, dtype=np.float64)
    if a.ndim == 0 or (width > 1 and a.ndim == 1):
        fp.write(_fmt_value(a, width).encode())
        return
    tname = {1: "scalar", 3: "vector"}[width]
    fp.write(b"nonuniform List<%s> \n%d\n(" % (tname.encode(), len(a)))
    if len(a):
        fp.write(memoryview(np.ascontiguousarray(a, "<f8")).cast("B"))
    fp.write(b")")


def write_field(path, name, cls, dims, internal, boundary, location="0", binary=False):
    """Write a vol*Field that OpenFOAM tools (foamToVTK, postProcess, paraFoam) read: ASCII, or with binary=True as
    writeFormat binary writes it (label 32, scalar 64 little-endian lists; the bits of the doubles, no formatting)."""
    if binary:
        return _write_field_binary(path, name, cls, dims, internal, boundary, location)
    width = _FIELD_WIDTH[cls]
    out = [
        "FoamFile\n{\n    version     2.0;\n    format      ascii;\n"
        f"    class       {cls};\n    location    \"{location}\";\n    object      {name};\n}}\n",
        "dimensions      [" + " ".join(f"{d:g}" for d in dims) + "];\n",
        "internalField   " + _fmt_value(internal, width) + ";\n",
        "boundaryField\n{",
    ]
    for pname, e in boundary.items():
        out.append(f"    {pname}\n    {{")
        for k, v in e.items():
            if isinstance(v, str):
                out.append(f"        {k} {v};")
            elif isinstance(v, (list, tuple)):
                out.append(f"        {k} {' '.join(map(str, v))};")
            elif isinstance(v, dict):
                continue
            else:
                out.append(f"        {k} {_fmt_value(v, width)};")
        out.append("    }")
    out.append("}\n")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(out))


def _write_field_binary(path, name, cls, dims, internal, boundary, location):
    width = _FIELD_WIDTH[cls]
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb", buffering=1 << 20) as fp:
        fp.write((
            "FoamFile\n{\n    version     2.0;\n    format      binary;\n"
            "    arch        \"LSB;label=32;scalar=64\";\n"
            f"    class       {cls};\n    location    \"{location}\";\n    object      {name};\n}}\n\n"
            "dimensions      [" + " ".join(f"{d:g}" for d in dims) + "];\n\n"
            "internalField   "
        ).encode())
        _write_binary_value(fp, internal, width)
        fp.write(b";\n\nboundaryField\n{\n")
        for pname, e in boundary.items():
            fp.write(f"    {pname}\n    {{\n".encode())
            for k, v in e.items():
                if isinstance(v, str):
                    fp.write(f"        {k} {v};\n".encode())
                elif isinstance(v, (list, tuple)):
                    fp.write((f"        {k} {' '.join(map(str, v))};\n").encode())
                elif isinstance(v, dict):
                    continue
                else:
                    fp.write(f"        {k} ".encode())
                    _write_binary_value(fp, v, width)
                    fp.write(b";\n")
            fp.write(b"    }\n")
        fp.write(b"}\n")
