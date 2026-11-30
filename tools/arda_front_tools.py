"""Reuse the native lexer and compiler for static developer tools."""
from functools import lru_cache
import ctypes as ct
from html import escape
import json
from pathlib import Path
import subprocess


class Diagnostic(ct.Structure):
    _fields_ = [("line", ct.c_int), ("column", ct.c_int), ("message", ct.c_char * 1024)]


TOKEN = ct.CFUNCTYPE(None, ct.c_void_p, ct.c_char_p, ct.c_char_p, ct.c_int, ct.c_int,
                    ct.c_size_t, ct.c_size_t)
SOURCE_DOC = ct.CFUNCTYPE(None, ct.c_void_p, ct.c_char_p)


def runtime_library(binary):
    directory = Path(binary).resolve().parent
    return (directory.parent / "lib" if directory.name == "bin" else directory) / "libarda.so"


@lru_cache(maxsize=4)
def native_frontend(binary):
    path = runtime_library(binary)
    # A sanitized C build can still run its CLI frontend out of process.
    # Loading its ASan runtime late would abort an uninstrumented Python.
    try:
        flags = path.with_name("flags.txt").read_text()
    except OSError:
        flags = ""
    if "-fsanitize=address" in flags and not hasattr(ct.CDLL(None), "__asan_init"):
        return None
    try:
        library = ct.CDLL(str(path))
        library.arda_abi_version.restype = ct.c_uint32
        if library.arda_abi_version() != 1:
            return None
        check = library.arda_source_check
        tokens = library.arda_source_tokens
        document = library.arda_source_doc
    except (AttributeError, OSError):
        return None
    check.argtypes = (ct.c_char_p, ct.c_char_p, ct.POINTER(Diagnostic))
    tokens.argtypes = (ct.c_char_p, ct.c_char_p, TOKEN, ct.c_void_p, ct.POINTER(Diagnostic))
    document.argtypes = (ct.c_char_p, ct.c_char_p, SOURCE_DOC, ct.c_void_p, ct.POINTER(Diagnostic))
    check.restype = tokens.restype = document.restype = ct.c_int
    return check, tokens, document


def in_process(api, data, path, operation):
    check, tokens, _ = api
    diagnostic = Diagnostic()
    result = []
    if operation == "check":
        status = check(data, str(path).encode(), ct.byref(diagnostic))
    else:
        @TOKEN
        def receive(_, kind, text, line, column, start, end):
            result.append(dict(kind=kind.decode(), text=text.decode(), line=line,
                               column=column, start=start, end=end))

        status = tokens(data, str(path).encode(), receive, None, ct.byref(diagnostic))
    if status:
        message = diagnostic.message.decode(errors="replace") or f"Arda frontend error {status}"
        if operation == "check":
            return [dict(path=str(path), line=diagnostic.line, column=diagnostic.column,
                         message=message)]
        raise ValueError(message)
    return result


def front(binary, data, path, *, operation):
    if len(data) > 16 * 1024 * 1024 or b"\0" in data or "\0" in str(path):
        raise ValueError("frontend expects a source of at most 16 MiB without NUL")
    if api := native_frontend(binary):
        return in_process(api, data, path, operation)
    # The original standalone binary remains usable with no shared library.
    args = {"check": ["check", "--json"], "tokens": ["--tokens-json"]}[operation]
    proc = subprocess.run([binary, *args, f"--source-name={path}", "-"], input=data,
                          capture_output=True, check=False, timeout=12)
    if proc.stdout:
        return json.loads(proc.stdout)
    message = proc.stderr.decode("utf-8", errors="replace").strip()
    raise ValueError(message or "Arda frontend returned no result")


def source_doc(binary, data, path):
    if len(data) > 16 * 1024 * 1024 or b"\0" in data or "\0" in str(path):
        raise ValueError("documentation expects a source of at most 16 MiB without NUL")
    if api := native_frontend(binary):
        _, _, document = api
        diagnostic = Diagnostic()
        records = []

        @SOURCE_DOC
        def receive(_, payload):
            records.append(payload)

        status = document(data, str(path).encode(), receive, None, ct.byref(diagnostic))
        if status:
            raise ValueError(diagnostic.message.decode(errors="replace") or "documentation failed")
        return json.loads(records[0])
    result = subprocess.run([binary, "doc", "--json", f"--source-name={path}", "-"], input=data,
                            capture_output=True, timeout=12, check=False)
    if result.returncode:
        diagnostic = json.loads(result.stdout) if result.stdout else []
        raise ValueError(diagnostic[0]["message"] if diagnostic else "documentation failed")
    return json.loads(result.stdout)


def documentation_details(record):
    for key in ("assumptions", "units", "cost", "plan"):
        value = record[key]
        if isinstance(value, dict):
            assumptions = value.get("assumptions")
            value = ", ".join(f"{field.replace('_', ' ')} = {item}" for field, item in value.items()
                              if field != "assumptions")
            if assumptions:
                value = f"{value}. {assumptions}"
        yield key.title(), value or "Unavailable"


def documentation_signature(record):
    parameters = ", ".join(param["name"] for param in record["parameters"])
    return f"{record['name']}({parameters})"


def documentation_markdown(record):
    sections = [f"`{documentation_signature(record)}`"]
    if record["formula_tex"]:
        sections.append(f"$$ {record['formula_tex']} $$")
    for title, value in documentation_details(record):
        if title == "Units":
            punctuation = "`*_{}[]()!|~$" + "\\"
            value = escape(value).translate({ord(char): "\\" + char for char in punctuation})
        sections.append(f"**{title}** — {value}")
    return "\n\n".join(sections)


STRUCTURAL = {"INDENT", "DEDENT", "NEWLINE", "EOF"}
OPEN = {"(", "[", "{"}
CLOSE = {")", "]", "}"}
OPERATORS = {"=", "==", "!=", "<", "<=", ">", ">=", "+", "-", "*", "/", "%", "->",
             "and", "or", "in"}
OPERANDS = {"ID", "NUM", "STR", "FSTRING", "nil", "true", "false", *CLOSE}


DIALECT_PAIRS = {
    "esta": ("let", "esta"), "caro": ("def", "caro"), "nan": ("return", "nan"),
    "qui": ("if", "qui"), "ai": ("else", "ai"), "tenna": ("while", "tenna"),
    "pedo": ("print", "pedo"), "true": ("true", "nae"), "false": ("false", "law"),
    "nil": ("nil", "mun"), "for": ("for", "an"), "class": ("class", "nost"),
    "import": ("import", "tol"), "throw": ("raise", "throw"),
}


def signature(tokens, dialect):
    return [(token["kind"], "" if dialect != "preserve" and token["kind"] in DIALECT_PAIRS
             else token["text"]) for token in tokens]


def gap(left, right, before_left):
    if right in CLOSE or right in {",", ".", ":"} or left in OPEN or left == ".":
        return b""
    if right in {"(", "["} and left in {"ID", ")", "]", "pedo"}:
        return b""
    if left == "not":
        return b" "
    if left in {"-", "!"} and before_left not in OPERANDS:
        return None
    if left in OPERATORS or right in OPERATORS or left in {",", ":"}:
        return b" "
    return None


def format_source(binary, data, path, dialect="preserve"):
    errors = front(binary, data, path, operation="check")
    if errors:
        raise ValueError(errors[0]["message"])
    tokens = front(binary, data, path, operation="tokens")
    scope = 0
    delimiters = 0
    previous = None
    before_previous = None
    edits = []
    for token in tokens:
        kind = token["kind"]
        if kind in STRUCTURAL:
            scope += (kind == "INDENT") - (kind == "DEDENT")
            continue
        offset = token["start"]
        if previous is None or token["line"] != previous["line"]:
            if delimiters == 0:
                start = offset - token["column"] + 1
                if data[start:offset].strip(b" \t") == b"":
                    edits.append((start, offset, b" " * (4 * scope)))
            before_previous = None
        else:
            start = previous["end"]
            replacement = gap(previous["kind"], kind, before_previous)
            if replacement is not None and not data[start:offset].strip(b" \t"):
                edits.append((start, offset, replacement))
            before_previous = previous["kind"]
        if dialect != "preserve" and kind in DIALECT_PAIRS:
            spelling = DIALECT_PAIRS[kind][dialect == "elvish"].encode()
            if data[offset:token["end"]] != spelling:
                edits.append((offset, token["end"], spelling))
        delimiters += (kind in OPEN) - (kind in CLOSE)
        previous = token

    fragments = []
    start = 0
    for first, last, replacement in edits:
        fragments.extend((data[start:first], replacement))
        start = last
    fragments.append(data[start:])
    changed = b"".join(fragments)
    if changed and not changed.endswith((b"\n", b"\r")):
        ending = b"\r\n" if b"\r\n" in data else b"\n"
        changed += ending
    if changed != data:
        after = front(binary, changed, path, operation="tokens")
        if signature(after, dialect) != signature(tokens, dialect) or front(binary, changed, path, operation="check"):
            raise ValueError(f"{path}: formatting changed the token stream")
    return changed
