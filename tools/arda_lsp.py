"""Stdio Language Server Protocol support backed by Arda's native frontend."""
from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
import json
from itertools import islice
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit

from arda_front_tools import (STRUCTURAL, documentation_markdown, format_source, front,
                              source_doc)
from arda_project import ProjectError, discover, read


KEYWORDS = (
    "let def fn if elif else while for in return class import as try catch raise pass with yield "
    "lambda break continue and or not nil true false print "
    "esta caro qui ai tenna an nan nost tol throw mun nae law pedo"
).split()
TOKEN_TYPES = ["keyword", "variable", "function", "number", "string", "operator", "comment"]
MAX_MESSAGE = 16 * 1024 * 1024
NEWLINES = re.compile(rb"\r\n|\r|\n")


def file_path(uri):
    parsed = urlsplit(uri)
    if parsed.scheme != "file" or parsed.netloc not in {"", "localhost"}:
        return None
    return Path(unquote(parsed.path)).resolve()


@lru_cache(maxsize=128)
def standard_module(binary, name):
    result = subprocess.run([binary, "--internal-standard-module", name], capture_output=True,
                            timeout=5, check=False)
    if result.returncode:
        return b"unknown", b""
    kind, _, source = result.stdout.partition(b"\n")
    return kind, source


@dataclass(frozen=True)
class Binding:
    token: dict
    scope: tuple
    kind: str
    module: str | None = None


class Document:
    def __init__(self, text, binary, uri):
        self.data = text.encode("utf-8")
        self.path = file_path(uri)
        self.starts = [0, *(m.end() for m in NEWLINES.finditer(self.data))]
        self.bindings = []
        self.states = [(0, ())]
        self.tokens = []
        self.documentation = None
        try:
            self.index(front(binary, self.data, self.path or uri, operation="tokens"))
        except ValueError:
            # A malformed token can interrupt lexing. Keep the valid prefix
            # useful for completion while the current line is being typed.
            note = front(binary, self.data, self.path or uri, operation="check")
            boundary = self.starts[min(max(note[0]["line"] - 1, 0), len(self.starts) - 1)] if note else 0
            if boundary:
                try:
                    self.index(front(binary, self.data[:boundary], self.path or uri, operation="tokens"))
                except ValueError:
                    pass

    def index(self, raw):
        scope = ()
        pending = []
        self.tokens = [token for token in raw if token["kind"] not in STRUCTURAL]
        cursor = 0
        for index, token in enumerate(raw):
            kind = token["kind"]
            if kind == "INDENT":
                scope = (*scope, index)
                self.states.append((token["start"], scope))
                for parameter in pending:
                    self.bindings.append(Binding(parameter, scope, "variable"))
                pending = []
                continue
            if kind == "DEDENT":
                if token["start"] == len(self.data):
                    continue
                scope = scope[:-1]
                self.states.append((token["start"], scope))
                continue
            if kind == "NEWLINE" or kind == "EOF":
                continue
            cursor += 1
            tail = self.tokens[cursor:cursor+3]
            if kind in {"esta", "caro", "class", "for"} and tail and tail[0]["kind"] == "ID":
                name = tail[0]
                category = "function" if kind == "caro" else "variable"
                if kind != "for":
                    self.bindings.append(Binding(name, scope, category))
                else:
                    pending = [name]
                if kind == "caro":
                    pending = parameters(islice(self.tokens, cursor+1, None))
            if kind == "import" and tail and tail[0]["kind"] in {"ID", "STR"}:
                target = tail[0]
                if len(tail) >= 3 and tail[1]["kind"] == "as" and tail[2]["kind"] == "ID":
                    self.bindings.append(Binding(tail[2], scope, "variable", target["text"]))
                elif target["kind"] == "ID":
                    self.bindings.append(Binding(target, scope, "variable", target["text"]))

    def math_documentation(self, binary, uri):
        if self.documentation is None:
            try:
                self.documentation = source_doc(binary, self.data, self.path or uri)
            except ValueError:
                self.documentation = []
        return self.documentation

    def scope(self, offset):
        # Structural tokens arrive in byte order, including adjacent dedents.
        return self.states[bisect_right(self.states, offset, key=lambda state: state[0])-1][1]

    def position(self, offset):
        row = bisect_right(self.starts, min(len(self.data), max(offset, 0))) - 1
        prefix = self.data[self.starts[row]:offset].decode("utf-8", errors="ignore")
        return {"line": row, "character": len(prefix.encode("utf-16-le")) // 2}

    def offset(self, position):
        row, units = position["line"], position["character"]
        if not isinstance(row, int) or not isinstance(units, int) or row < 0 or units < 0:
            raise ValueError("invalid UTF-16 position")
        if row >= len(self.starts):
            return len(self.data)
        start = self.starts[row]
        end = self.starts[row+1] if row+1 < len(self.starts) else len(self.data)
        for char in self.data[start:end].rstrip(b"\r\n").decode("utf-8"):
            size = 1 + (ord(char) > 0xFFFF)
            if units < size:
                break
            start += len(char.encode("utf-8"))
            units -= size
        return start

    def span(self, start, end):
        return {"start": self.position(start), "end": self.position(end)}

    def visible(self, offset):
        enclosing = self.scope(offset)
        names = {}
        for binding in self.bindings:
            if binding.token["start"] > offset or enclosing[:len(binding.scope)] != binding.scope:
                continue
            old = names.get(binding.token["text"])
            if old is None or len(old.scope) <= len(binding.scope):
                names[binding.token["text"]] = binding
        return names

    def semantic(self):
        pieces = []
        last_end = {}
        callable_names = {b.token["start"] for b in self.bindings if b.kind == "function"}
        for token in self.tokens:
            kind = token["kind"]
            row = token["line"] - 1
            last_end[row] = token["end"]
            if kind == "ID":
                label = "function" if token["start"] in callable_names else "variable"
            elif kind in {"NUM", "STR", "FSTRING"}:
                label = {"NUM": "number", "STR": "string", "FSTRING": "string"}[kind]
            elif token["text"] in KEYWORDS:
                label = "keyword"
            else:
                label = "operator"
            pieces.append((token["start"], token["end"], label))
        for row, start in enumerate(self.starts):
            start = last_end.get(row, start)
            finish = self.starts[row+1] if row+1 < len(self.starts) else len(self.data)
            tail = self.data[start:finish].rstrip(b"\r\n")
            content = tail.lstrip(b" \t")
            if content.startswith((b"#", b"//")):
                pieces.append((start + len(tail) - len(content), start + len(tail), "comment"))
        result = []
        prev_line = prev_char = 0
        for first, last, label in sorted(pieces):
            start, end = self.position(first), self.position(last)
            row, col = start["line"], start["character"]
            if end["line"] != row or end["character"] <= col:
                continue
            result.extend((row-prev_line, col if row != prev_line else col-prev_char,
                           end["character"]-col, TOKEN_TYPES.index(label), 0))
            prev_line, prev_char = row, col
        return {"data": result}


def parameters(tokens):
    first = next(tokens, None)
    if not first or first["kind"] != "(":
        return []
    depth, seek = 1, True
    result = []
    for token in tokens:
        kind = token["kind"]
        if depth == 1 and seek and kind == "ID":
            result.append(token)
            seek = False
        if depth == 1 and kind == ",":
            seek = True
        depth += (kind in {"(", "[", "{"}) - (kind in {")", "]", "}"})
        if depth == 0:
            break
    return result


class Server:
    def __init__(self, binary):
        self.binary = binary
        self.documents = {}
        self.root = None
        self.shutdown = False

    def send(self, message):
        data = json.dumps({"jsonrpc": "2.0", **message}, ensure_ascii=False).encode("utf-8")
        sys.stdout.buffer.write(f"Content-Length: {len(data)}\r\n\r\n".encode("ascii") + data)
        sys.stdout.buffer.flush()

    def from_disk(self, uri):
        path = file_path(uri)
        if path is None:
            raise ValueError("only file URI documents may be loaded from disk")
        return Document(read(path, MAX_MESSAGE).decode("utf-8"), self.binary, uri)

    def open(self, uri, text, version):
        document = Document(text, self.binary, uri)
        self.documents[uri] = document
        found = front(self.binary, document.data, document.path or uri, operation="check")
        diagnostics = []
        for issue in found:
            line = min(max(issue["line"] - 1, 0), len(document.starts)-1)
            start = min(len(document.data), document.starts[line] + issue["column"] - 1)
            position = document.position(start)
            diagnostics.append({"range": {"start": position, "end": position},
                                "severity": 1, "source": "arda", "message": issue["message"]})
        self.send({"method": "textDocument/publishDiagnostics",
                   "params": {"uri": uri, "version": version, "diagnostics": diagnostics}})

    def module(self, document, name):
        if not document.path:
            return None
        root = self.root or document.path.parent
        if not document.path.is_relative_to(root):
            return None
        explicit_standard = name.startswith("std:")
        standard = name[4:] if explicit_standard else name
        if explicit_standard or ("/" not in name and ":" not in name and not name.endswith(".arda")):
            kind, source = standard_module(self.binary, standard)
            if kind == b"embedded":
                path = Path(__file__).resolve().parents[1] / "lib" / f"{standard}.arda"
                if path.is_file() and read(path, MAX_MESSAGE) == source:
                    return path, source
                return None
            if explicit_standard or kind != b"absent":
                return None
        if name.startswith("pkg:"):
            try:
                project = discover(document.path)
                if not project or not project.root.is_relative_to(root):
                    return None
                project.verify()
            except ProjectError:
                return None
            item = project.packages.get(name[4:])
            if item is None:
                return None
            path = project.root / item.location / "main.arda"
            return path, item.files["main.arda"]
        target = name if name.endswith(".arda") else name + ".arda"
        path = (document.path.parent / target).resolve()
        return (path, None) if path.is_relative_to(root) and path.is_file() else None

    def definition(self, document, uri, offset):
        previous = []
        visible = document.visible(offset)
        for token in document.tokens:
            if token["start"] <= offset < token["end"] and token["kind"] == "ID":
                chosen = visible.get(token["text"])
                if len(previous) == 2 and previous[1]["kind"] == ".":
                    alias = visible.get(previous[0]["text"])
                    resolved = self.module(document, alias.module) if alias and alias.module else None
                    if resolved is None:
                        return None
                    path, verified_bytes = resolved
                    uri = path.as_uri()
                    target = self.documents.get(uri)
                    if verified_bytes is not None:
                        if target is not None and target.data != verified_bytes:
                            return None
                        document = target or Document(verified_bytes.decode("utf-8"), self.binary, uri)
                    else:
                        document = target or self.from_disk(uri)
                    chosen = next((item for item in document.bindings
                                   if not item.scope and item.token["text"] == token["text"]), None)
                if chosen:
                    location = {"uri": uri,
                                "range": document.span(chosen.token["start"], chosen.token["end"])}
                    return location, document
                return None
            if token["start"] > offset:
                break
            previous = [*previous[-1:], token]
        return None

    def request(self, method, params):
        if method == "initialize":
            root = params.get("rootUri")
            folders = params.get("workspaceFolders") or []
            if not root and folders:
                root = folders[0].get("uri")
            self.root = file_path(root) if root else None
            return {"capabilities": {"positionEncoding": "utf-16", "textDocumentSync": 1,
                                     "completionProvider": {}, "definitionProvider": True, "hoverProvider": True,
                                     "documentFormattingProvider": True,
                                     "semanticTokensProvider": {
                                         "legend": {"tokenTypes": TOKEN_TYPES, "tokenModifiers": []},
                                         "full": True}}, "serverInfo": {"name": "Arda"}}
        if method == "shutdown":
            self.shutdown = True
            return None
        supported = {"textDocument/completion", "textDocument/definition", "textDocument/hover",
                     "textDocument/semanticTokens/full", "textDocument/formatting"}
        if method not in supported:
            raise NotImplementedError(method)
        uri = params["textDocument"]["uri"]
        doc = self.documents.get(uri) or self.from_disk(uri)
        if method == "textDocument/formatting":
            dialect = params.get("options", {}).get("ardaDialect", "preserve")
            if dialect not in {"preserve", "english", "elvish"}:
                raise ValueError("invalid Arda formatter dialect")
            new = format_source(self.binary, doc.data, doc.path or uri, dialect)
            return [] if new == doc.data else [{"range": doc.span(0, len(doc.data)),
                                                "newText": new.decode("utf-8")}]
        if method == "textDocument/semanticTokens/full":
            return doc.semantic()
        offset = doc.offset(params["position"])
        if method in {"textDocument/definition", "textDocument/hover"}:
            resolved = self.definition(doc, uri, offset)
            if resolved is None:
                return None
            location, target = resolved
            if method == "textDocument/definition":
                return location
            target_uri = location["uri"]
            position = location["range"]["start"]
            start = target.offset(position)
            binding = next((item for item in target.bindings
                            if item.kind == "function" and item.token["start"] == start), None)
            if binding:
                for record in target.math_documentation(self.binary, target_uri):
                    if record["line"] == position["line"] + 1 and record["name"] == binding.token["text"]:
                        return {"contents": {"kind": "markdown", "value": documentation_markdown(record)}}
            return None
        entries = {name: 14 for name in KEYWORDS}
        entries.update({name: 3 if b.kind == "function" else 6
                        for name, b in doc.visible(offset).items()})
        return [{"label": label, "kind": kind} for label, kind in sorted(entries.items())]

    def notification(self, method, params):
        if method == "textDocument/didOpen":
            doc = params["textDocument"]
            self.open(doc["uri"], doc["text"], doc.get("version"))
        elif method == "textDocument/didChange":
            doc = params["textDocument"]
            self.open(doc["uri"], params["contentChanges"][-1]["text"], doc.get("version"))
        elif method == "textDocument/didClose":
            uri = params["textDocument"]["uri"]
            self.documents.pop(uri, None)
            self.send({"method": "textDocument/publishDiagnostics", "params": {"uri": uri, "diagnostics": []}})


def packet(stream):
    length = None
    for _ in range(16):
        header = stream.readline(8193)
        if not header:
            return None
        if header in (b"\r\n", b"\n"):
            break
        if len(header) > 8192 or b":" not in header:
            raise ValueError("invalid LSP header")
        key, value = header.split(b":", 1)
        if key.lower() == b"content-length":
            length = int(value.strip())
    else:
        raise ValueError("too many LSP headers")
    if length is None or not 0 < length <= MAX_MESSAGE:
        raise ValueError("invalid LSP content length")
    data = stream.read(length)
    if len(data) != length:
        raise ValueError("incomplete LSP message")
    return json.loads(data)


def serve(binary):
    server = Server(binary)
    while (message := packet(sys.stdin.buffer)) is not None:
        if not isinstance(message, dict):
            server.send({"id": None, "error": {"code": -32600, "message": "invalid request"}})
            continue
        method, params = message.get("method"), message.get("params") or {}
        if method == "exit":
            return 0 if server.shutdown else 1
        identifier = message.get("id")
        try:
            if "id" in message:
                result = server.request(method, params)
                server.send({"id": identifier, "result": result})
            else:
                server.notification(method, params)
        except (KeyError, IndexError, TypeError, ValueError, OSError, subprocess.TimeoutExpired,
                NotImplementedError) as error:
            if "id" in message:
                code = -32601 if isinstance(error, NotImplementedError) else -32602
                server.send({"id": identifier, "error": {"code": code, "message": str(error)}})
            else:
                print(f"arda lsp: {error}", file=sys.stderr)
    return 0
