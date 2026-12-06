import ast
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path
import re
from typing import Any

from langchain_text_splitters import Language, RecursiveCharacterTextSplitter
from tree_sitter import Language as TSLanguage, Parser as TSParser

from app.core.config import settings
from app.services.github_discovery import EligibleFile


@dataclass(frozen=True)
class ParsedChunk:
    chunk_id: str
    file_path: str
    language: str
    file_category: str
    chunk_type: str
    class_name: str
    function_name: str
    start_line: int
    end_line: int
    content_hash: str
    original_source: str
    enriched_text: str
    github_url: str


@dataclass(frozen=True)
class ParsedEdge:
    source_symbol: str
    target_symbol: str
    edge_type: str
    source_file: str
    line_number: int


@dataclass(frozen=True)
class ParsedFileResult:
    file_path: str
    language: str
    file_category: str
    content_hash: str
    line_count: int
    summary: str
    symbols: list[dict[str, Any]]
    imports: list[str]
    chunks: list[ParsedChunk]
    edges: list[ParsedEdge]
    parse_error: str | None = None


_BUILTIN_CALL_NOISE = {
    "print", "len", "str", "int", "float", "bool", "list", "dict", "set", "tuple",
    "range", "enumerate", "zip", "sorted", "min", "max", "sum", "any", "all",
    "isinstance", "issubclass", "hasattr", "getattr", "setattr", "super", "type",
    "open", "append", "extend", "strip", "split", "join", "items", "keys", "values",
    "get", "pop", "format", "encode", "decode", "console", "log", "map", "filter",
}


def _slice_lines(lines: list[str], start_line: int, end_line: int) -> str:
    s = max(1, start_line)
    e = min(len(lines), max(s, end_line))
    return "\n".join(lines[s - 1 : e])


def _build_enriched_text(
    *,
    repo_name: str,
    commit_sha: str,
    file_path: str,
    language: str,
    file_category: str,
    chunk_type: str,
    class_name: str,
    function_name: str,
    imports: list[str],
    original_source: str,
) -> str:
    short_sha = commit_sha[:7] if commit_sha else "HEAD"
    imp_str = ", ".join(imports[:8]) if imports else "-"
    return (
        f"Repository: {repo_name} | Commit: {short_sha} | File: {file_path} "
        f"({file_category}, {language})\n"
        f"Structure: {chunk_type} | Class: {class_name or '-'} | Symbol: {function_name or '-'}\n"
        f"Imports: {imp_str}\n"
        f"Code:\n{original_source}"
    )


def _make_chunk(
    *,
    repo_id: str,
    repo_name: str,
    commit_sha: str,
    github_base_url: str | None,
    file_info: EligibleFile,
    chunk_index: int,
    chunk_type: str,
    class_name: str,
    function_name: str,
    start_line: int,
    end_line: int,
    original_source: str,
    imports: list[str],
) -> ParsedChunk:
    clean_src = original_source.rstrip()
    content_hash = hashlib.sha256(
        f"{file_info.rel_path}:{start_line}:{end_line}:{clean_src}".encode("utf-8")
    ).hexdigest()
    enriched = _build_enriched_text(
        repo_name=repo_name,
        commit_sha=commit_sha,
        file_path=file_info.rel_path,
        language=file_info.language,
        file_category=file_info.file_category,
        chunk_type=chunk_type,
        class_name=class_name,
        function_name=function_name,
        imports=imports,
        original_source=clean_src,
    )
    pin_ref = commit_sha if commit_sha and commit_sha != "local" else "main"
    github_url = (
        f"{github_base_url}/blob/{pin_ref}/{file_info.rel_path}#L{start_line}-L{end_line}"
        if github_base_url
        else ""
    )
    return ParsedChunk(
        chunk_id=f"{repo_id}:{file_info.rel_path}:{chunk_index}",
        file_path=file_info.rel_path,
        language=file_info.language,
        file_category=file_info.file_category,
        chunk_type=chunk_type,
        class_name=class_name,
        function_name=function_name,
        start_line=start_line,
        end_line=max(start_line, end_line),
        content_hash=content_hash,
        original_source=clean_src,
        enriched_text=enriched,
        github_url=github_url,
    )


def _extract_python_calls(node: ast.AST) -> list[str]:
    calls: list[str] = []
    seen: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            name = ""
            if isinstance(child.func, ast.Name):
                name = child.func.id
            elif isinstance(child.func, ast.Attribute):
                name = child.func.attr
            if name and name not in _BUILTIN_CALL_NOISE and name not in seen and len(name) >= 2:
                seen.add(name)
                calls.append(name)
    return calls


def _parse_python_ast(
    *,
    repo_id: str,
    repo_name: str,
    commit_sha: str,
    github_base_url: str | None,
    file_info: EligibleFile,
) -> ParsedFileResult:
    lines = file_info.content.splitlines()
    try:
        tree = ast.parse(file_info.content)
    except SyntaxError as exc:
        fallback = _parse_generic_file(
            repo_id=repo_id,
            repo_name=repo_name,
            commit_sha=commit_sha,
            github_base_url=github_base_url,
            file_info=file_info,
            lc_lang=Language.PYTHON,
        )
        return ParsedFileResult(
            file_path=fallback.file_path,
            language=fallback.language,
            file_category=fallback.file_category,
            content_hash=fallback.content_hash,
            line_count=fallback.line_count,
            summary=fallback.summary,
            symbols=fallback.symbols,
            imports=fallback.imports,
            chunks=fallback.chunks,
            edges=fallback.edges,
            parse_error=f"Python AST SyntaxError at line {exc.lineno}: {exc.msg}",
        )

    imports: list[str] = []
    import_lines: list[int] = []
    symbols: list[dict[str, Any]] = []
    chunks: list[ParsedChunk] = []
    edges: list[ParsedEdge] = []
    covered_lines: set[int] = set()

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
                edges.append(
                    ParsedEdge(
                        source_symbol=file_info.rel_path,
                        target_symbol=alias.name,
                        edge_type="imports",
                        source_file=file_info.rel_path,
                        line_number=node.lineno,
                    )
                )
            import_lines.extend(range(node.lineno, (node.end_lineno or node.lineno) + 1))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod:
                imports.append(mod)
                edges.append(
                    ParsedEdge(
                        source_symbol=file_info.rel_path,
                        target_symbol=mod,
                        edge_type="imports",
                        source_file=file_info.rel_path,
                        line_number=node.lineno,
                    )
                )
            import_lines.extend(range(node.lineno, (node.end_lineno or node.lineno) + 1))

    if import_lines:
        s_imp, e_imp = min(import_lines), max(import_lines)
        imp_src = _slice_lines(lines, s_imp, e_imp)
        if imp_src.strip():
            chunks.append(
                _make_chunk(
                    repo_id=repo_id,
                    repo_name=repo_name,
                    commit_sha=commit_sha,
                    github_base_url=github_base_url,
                    file_info=file_info,
                    chunk_index=len(chunks),
                    chunk_type="imports",
                    class_name="",
                    function_name="",
                    start_line=s_imp,
                    end_line=e_imp,
                    original_source=imp_src,
                    imports=imports,
                )
            )
            covered_lines.update(range(s_imp, e_imp + 1))

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            c_start = node.lineno
            c_end = node.end_lineno or c_start
            covered_lines.update(range(c_start, c_end + 1))
            symbols.append(
                {"name": node.name, "kind": "class", "start_line": c_start, "end_line": c_end}
            )
            for base in node.bases:
                base_name = ast.unparse(base) if hasattr(ast, "unparse") else ""
                if base_name:
                    edges.append(
                        ParsedEdge(
                            source_symbol=node.name,
                            target_symbol=base_name,
                            edge_type="inherits",
                            source_file=file_info.rel_path,
                            line_number=c_start,
                        )
                    )

            methods = [
                m for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            # Chunk 1: Class signature + docstring + __init__ (if present)
            init_method = next((m for m in methods if m.name == "__init__"), None)
            first_other = next((m for m in methods if m.name != "__init__"), None)
            header_end = (
                (init_method.end_lineno or init_method.lineno)
                if init_method is not None
                else (first_other.lineno - 1 if first_other is not None else c_end)
            )
            header_end = max(c_start, min(header_end, c_end))
            header_src = _slice_lines(lines, c_start, header_end)
            chunks.append(
                _make_chunk(
                    repo_id=repo_id,
                    repo_name=repo_name,
                    commit_sha=commit_sha,
                    github_base_url=github_base_url,
                    file_info=file_info,
                    chunk_index=len(chunks),
                    chunk_type="class",
                    class_name=node.name,
                    function_name="__init__" if init_method else "",
                    start_line=c_start,
                    end_line=header_end,
                    original_source=header_src,
                    imports=imports,
                )
            )
            if init_method is not None:
                for called in _extract_python_calls(init_method):
                    edges.append(
                        ParsedEdge(
                            source_symbol=f"{node.name}.__init__",
                            target_symbol=called,
                            edge_type="calls",
                            source_file=file_info.rel_path,
                            line_number=init_method.lineno,
                        )
                    )

            for m in methods:
                if m.name == "__init__":
                    continue
                m_start = m.lineno
                m_end = m.end_lineno or m_start
                symbols.append(
                    {
                        "name": f"{node.name}.{m.name}",
                        "kind": "method",
                        "start_line": m_start,
                        "end_line": m_end,
                    }
                )
                m_src = _slice_lines(lines, m_start, m_end)
                chunks.append(
                    _make_chunk(
                        repo_id=repo_id,
                        repo_name=repo_name,
                        commit_sha=commit_sha,
                        github_base_url=github_base_url,
                        file_info=file_info,
                        chunk_index=len(chunks),
                        chunk_type="method",
                        class_name=node.name,
                        function_name=m.name,
                        start_line=m_start,
                        end_line=m_end,
                        original_source=m_src,
                        imports=imports,
                    )
                )
                for called in _extract_python_calls(m):
                    edges.append(
                        ParsedEdge(
                            source_symbol=f"{node.name}.{m.name}",
                            target_symbol=called,
                            edge_type="calls",
                            source_file=file_info.rel_path,
                            line_number=m_start,
                        )
                    )

        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            f_start = node.lineno
            f_end = node.end_lineno or f_start
            covered_lines.update(range(f_start, f_end + 1))
            symbols.append(
                {"name": node.name, "kind": "function", "start_line": f_start, "end_line": f_end}
            )
            f_src = _slice_lines(lines, f_start, f_end)
            chunks.append(
                _make_chunk(
                    repo_id=repo_id,
                    repo_name=repo_name,
                    commit_sha=commit_sha,
                    github_base_url=github_base_url,
                    file_info=file_info,
                    chunk_index=len(chunks),
                    chunk_type="function",
                    class_name="",
                    function_name=node.name,
                    start_line=f_start,
                    end_line=f_end,
                    original_source=f_src,
                    imports=imports,
                )
            )
            edge_kind = "tests" if file_info.file_category == "testing" else "calls"
            for called in _extract_python_calls(node):
                edges.append(
                    ParsedEdge(
                        source_symbol=node.name,
                        target_symbol=called,
                        edge_type=edge_kind,
                        source_file=file_info.rel_path,
                        line_number=f_start,
                    )
                )

    # Capture remaining non-empty module-level constants / router definitions
    uncovered_blocks: list[tuple[int, int, str]] = []
    buf: list[str] = []
    block_start = 0
    for idx, line in enumerate(lines, start=1):
        if idx in covered_lines:
            if buf and "\n".join(buf).strip():
                uncovered_blocks.append((block_start, idx - 1, "\n".join(buf)))
            buf = []
            block_start = 0
            continue
        if not buf:
            block_start = idx
        buf.append(line)
    if buf and "\n".join(buf).strip():
        uncovered_blocks.append((block_start, len(lines), "\n".join(buf)))

    for b_start, b_end, b_src in uncovered_blocks:
        if len(b_src.strip()) < 16:
            continue
        chunks.append(
            _make_chunk(
                repo_id=repo_id,
                repo_name=repo_name,
                commit_sha=commit_sha,
                github_base_url=github_base_url,
                file_info=file_info,
                chunk_index=len(chunks),
                chunk_type="module",
                class_name="",
                function_name="",
                start_line=b_start,
                end_line=b_end,
                original_source=b_src,
                imports=imports,
            )
        )

    if not chunks:
        chunks.append(
            _make_chunk(
                repo_id=repo_id,
                repo_name=repo_name,
                commit_sha=commit_sha,
                github_base_url=github_base_url,
                file_info=file_info,
                chunk_index=0,
                chunk_type="module",
                class_name="",
                function_name="",
                start_line=1,
                end_line=max(1, len(lines)),
                original_source=file_info.content,
                imports=imports,
            )
        )

    sym_names = [s["name"] for s in symbols[:6]]
    summary = (
        f"{file_info.file_category.replace('_', ' ').title()} Python module ({file_info.line_count} lines)"
        + (f" defining {', '.join(sym_names)}" if sym_names else "")
        + "."
    )
    return ParsedFileResult(
        file_path=file_info.rel_path,
        language=file_info.language,
        file_category=file_info.file_category,
        content_hash=file_info.content_hash,
        line_count=file_info.line_count,
        summary=summary,
        symbols=symbols,
        imports=sorted(set(imports)),
        chunks=chunks,
        edges=edges,
    )


@lru_cache(maxsize=4)
def _get_ts_parser(lang_key: str) -> TSParser:
    import tree_sitter_javascript
    import tree_sitter_typescript

    if lang_key == "javascript":
        return TSParser(TSLanguage(tree_sitter_javascript.language()))
    if lang_key == "tsx":
        return TSParser(TSLanguage(tree_sitter_typescript.language_tsx()))
    return TSParser(TSLanguage(tree_sitter_typescript.language_typescript()))


def _ts_node_name(node, src_bytes: bytes) -> str:
    name_node = node.child_by_field_name("name")
    if name_node is not None:
        return src_bytes[name_node.start_byte : name_node.end_byte].decode("utf-8", errors="ignore")
    for child in node.children:
        if child.type in ("identifier", "type_identifier", "property_identifier"):
            return src_bytes[child.start_byte : child.end_byte].decode("utf-8", errors="ignore")
    return ""


def _parse_js_ts_treesitter(
    *,
    repo_id: str,
    repo_name: str,
    commit_sha: str,
    github_base_url: str | None,
    file_info: EligibleFile,
) -> ParsedFileResult:
    ext = Path(file_info.rel_path).suffix.lower()
    lang_key = "javascript" if file_info.language == "javascript" else ("tsx" if ext == ".tsx" else "typescript")
    parser = _get_ts_parser(lang_key)
    src_bytes = file_info.content.encode("utf-8", errors="ignore")
    tree = parser.parse(src_bytes)
    lines = file_info.content.splitlines()

    imports: list[str] = []
    symbols: list[dict[str, Any]] = []
    chunks: list[ParsedChunk] = []
    edges: list[ParsedEdge] = []

    def _walk_calls(root_node, source_sym: str):
        stack = [root_node]
        seen: set[str] = set()
        while stack:
            cur = stack.pop()
            if cur.type == "call_expression":
                fn_node = cur.child_by_field_name("function")
                if fn_node is not None:
                    raw_fn = src_bytes[fn_node.start_byte : fn_node.end_byte].decode("utf-8", errors="ignore")
                    callee = raw_fn.split(".")[-1].strip()
                    if callee and callee not in _BUILTIN_CALL_NOISE and callee not in seen and len(callee) >= 2:
                        seen.add(callee)
                        edges.append(
                            ParsedEdge(
                                source_symbol=source_sym,
                                target_symbol=callee,
                                edge_type="calls",
                                source_file=file_info.rel_path,
                                line_number=cur.start_point[0] + 1,
                            )
                        )
            stack.extend(cur.children)

    for top in tree.root_node.children:
        node = top
        if top.type == "export_statement":
            decl = top.child_by_field_name("declaration")
            if decl is not None:
                node = decl

        s_line = top.start_point[0] + 1
        e_line = top.end_point[0] + 1

        if top.type == "import_statement":
            raw_imp = src_bytes[top.start_byte : top.end_byte].decode("utf-8", errors="ignore")
            m = re.search(r"""from\s+['"]([^'"]+)['"]""", raw_imp)
            if m:
                mod = m.group(1)
                imports.append(mod)
                edges.append(
                    ParsedEdge(
                        source_symbol=file_info.rel_path,
                        target_symbol=mod,
                        edge_type="imports",
                        source_file=file_info.rel_path,
                        line_number=s_line,
                    )
                )
        elif node.type in ("function_declaration", "generator_function_declaration"):
            fn_name = _ts_node_name(node, src_bytes) or "anonymous"
            symbols.append({"name": fn_name, "kind": "function", "start_line": s_line, "end_line": e_line})
            chunks.append(
                _make_chunk(
                    repo_id=repo_id,
                    repo_name=repo_name,
                    commit_sha=commit_sha,
                    github_base_url=github_base_url,
                    file_info=file_info,
                    chunk_index=len(chunks),
                    chunk_type="function",
                    class_name="",
                    function_name=fn_name,
                    start_line=s_line,
                    end_line=e_line,
                    original_source=_slice_lines(lines, s_line, e_line),
                    imports=imports,
                )
            )
            _walk_calls(node, fn_name)
        elif node.type in ("class_declaration", "interface_declaration", "type_alias_declaration"):
            cls_name = _ts_node_name(node, src_bytes) or "TypeOrClass"
            kind = "class" if node.type == "class_declaration" else "interface"
            symbols.append({"name": cls_name, "kind": kind, "start_line": s_line, "end_line": e_line})
            chunks.append(
                _make_chunk(
                    repo_id=repo_id,
                    repo_name=repo_name,
                    commit_sha=commit_sha,
                    github_base_url=github_base_url,
                    file_info=file_info,
                    chunk_index=len(chunks),
                    chunk_type=kind,
                    class_name=cls_name,
                    function_name="",
                    start_line=s_line,
                    end_line=e_line,
                    original_source=_slice_lines(lines, s_line, e_line),
                    imports=imports,
                )
            )
            _walk_calls(node, cls_name)
        elif node.type == "lexical_declaration":
            # Handle exported const Component = (...) => ... or const handler = (...) => ...
            for decl in node.children:
                if decl.type == "variable_declarator":
                    var_name = _ts_node_name(decl, src_bytes)
                    if var_name and e_line - s_line >= 1:
                        symbols.append(
                            {"name": var_name, "kind": "function", "start_line": s_line, "end_line": e_line}
                        )
                        chunks.append(
                            _make_chunk(
                                repo_id=repo_id,
                                repo_name=repo_name,
                                commit_sha=commit_sha,
                                github_base_url=github_base_url,
                                file_info=file_info,
                                chunk_index=len(chunks),
                                chunk_type="function",
                                class_name="",
                                function_name=var_name,
                                start_line=s_line,
                                end_line=e_line,
                                original_source=_slice_lines(lines, s_line, e_line),
                                imports=imports,
                            )
                        )
                        _walk_calls(decl, var_name)

    if not chunks:
        return _parse_generic_file(
            repo_id=repo_id,
            repo_name=repo_name,
            commit_sha=commit_sha,
            github_base_url=github_base_url,
            file_info=file_info,
            lc_lang=Language.TS if file_info.language == "typescript" else Language.JS,
        )

    sym_names = [s["name"] for s in symbols[:6]]
    summary = (
        f"{file_info.file_category.replace('_', ' ').title()} {file_info.language.title()} module "
        f"({file_info.line_count} lines)"
        + (f" defining {', '.join(sym_names)}" if sym_names else "")
        + "."
    )
    return ParsedFileResult(
        file_path=file_info.rel_path,
        language=file_info.language,
        file_category=file_info.file_category,
        content_hash=file_info.content_hash,
        line_count=file_info.line_count,
        summary=summary,
        symbols=symbols,
        imports=sorted(set(imports)),
        chunks=chunks,
        edges=edges,
    )


def _parse_markdown_sections(
    *,
    repo_id: str,
    repo_name: str,
    commit_sha: str,
    github_base_url: str | None,
    file_info: EligibleFile,
) -> ParsedFileResult:
    lines = file_info.content.splitlines()
    sections: list[tuple[str, int, int]] = []
    current_heading = Path(file_info.rel_path).name
    sec_start = 1

    for idx, line in enumerate(lines, start=1):
        if re.match(r"^#{1,3}\s+\S+", line):
            if idx > sec_start:
                sections.append((current_heading, sec_start, idx - 1))
            current_heading = line.lstrip("#").strip()[:120]
            sec_start = idx
    if sec_start <= len(lines):
        sections.append((current_heading, sec_start, len(lines)))

    chunks: list[ParsedChunk] = []
    symbols: list[dict[str, Any]] = []
    for heading, s_line, e_line in sections:
        sec_text = _slice_lines(lines, s_line, e_line)
        if not sec_text.strip():
            continue
        symbols.append({"name": heading, "kind": "doc_section", "start_line": s_line, "end_line": e_line})
        chunks.append(
            _make_chunk(
                repo_id=repo_id,
                repo_name=repo_name,
                commit_sha=commit_sha,
                github_base_url=github_base_url,
                file_info=file_info,
                chunk_index=len(chunks),
                chunk_type="doc_section",
                class_name="",
                function_name=heading,
                start_line=s_line,
                end_line=e_line,
                original_source=sec_text,
                imports=[],
            )
        )

    return ParsedFileResult(
        file_path=file_info.rel_path,
        language=file_info.language,
        file_category=file_info.file_category,
        content_hash=file_info.content_hash,
        line_count=file_info.line_count,
        summary=f"Documentation file ({file_info.line_count} lines, {len(chunks)} sections).",
        symbols=symbols,
        imports=[],
        chunks=chunks,
        edges=[],
    )


def _locate_line_span(full_text: str, chunk_text: str, cursor: int) -> tuple[int, int, int]:
    idx = full_text.find(chunk_text, max(0, cursor - settings.chunk_overlap))
    if idx == -1:
        idx = full_text.find(chunk_text)
    if idx == -1:
        idx = 0
    s_line = full_text[:idx].count("\n") + 1
    e_line = s_line + chunk_text.count("\n")
    return s_line, max(s_line, e_line), idx + len(chunk_text)


def _parse_generic_file(
    *,
    repo_id: str,
    repo_name: str,
    commit_sha: str,
    github_base_url: str | None,
    file_info: EligibleFile,
    lc_lang: Language | None = None,
) -> ParsedFileResult:
    if lc_lang is not None:
        splitter = RecursiveCharacterTextSplitter.from_language(
            language=lc_lang,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
    else:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )

    pieces = splitter.split_text(file_info.content) or [file_info.content]
    chunks: list[ParsedChunk] = []
    chunk_type = "config" if file_info.file_category in ("configuration", "infrastructure") else "module"
    cursor = 0
    for piece in pieces:
        s_line, e_line, cursor = _locate_line_span(file_info.content, piece, cursor)
        chunks.append(
            _make_chunk(
                repo_id=repo_id,
                repo_name=repo_name,
                commit_sha=commit_sha,
                github_base_url=github_base_url,
                file_info=file_info,
                chunk_index=len(chunks),
                chunk_type=chunk_type,
                class_name="",
                function_name="",
                start_line=s_line,
                end_line=e_line,
                original_source=piece,
                imports=[],
            )
        )

    return ParsedFileResult(
        file_path=file_info.rel_path,
        language=file_info.language,
        file_category=file_info.file_category,
        content_hash=file_info.content_hash,
        line_count=file_info.line_count,
        summary=f"{file_info.file_category.replace('_', ' ').title()} {file_info.language} file ({file_info.line_count} lines).",
        symbols=[],
        imports=[],
        chunks=chunks,
        edges=[],
    )


def parse_repository_file(
    *,
    repo_id: str,
    repo_name: str,
    commit_sha: str,
    github_base_url: str | None,
    file_info: EligibleFile,
) -> ParsedFileResult:
    """Route file to Python AST, Tree-sitter JS/TS, Markdown section, or language-aware splitter."""
    if file_info.language == "python":
        return _parse_python_ast(
            repo_id=repo_id,
            repo_name=repo_name,
            commit_sha=commit_sha,
            github_base_url=github_base_url,
            file_info=file_info,
        )
    if file_info.language in ("javascript", "typescript"):
        return _parse_js_ts_treesitter(
            repo_id=repo_id,
            repo_name=repo_name,
            commit_sha=commit_sha,
            github_base_url=github_base_url,
            file_info=file_info,
        )
    if file_info.language == "markdown":
        return _parse_markdown_sections(
            repo_id=repo_id,
            repo_name=repo_name,
            commit_sha=commit_sha,
            github_base_url=github_base_url,
            file_info=file_info,
        )
    lang_map = {
        "go": Language.GO,
        "rust": Language.RUST,
        "java": Language.JAVA,
        "c": Language.C,
        "cpp": Language.CPP,
    }
    return _parse_generic_file(
        repo_id=repo_id,
        repo_name=repo_name,
        commit_sha=commit_sha,
        github_base_url=github_base_url,
        file_info=file_info,
        lc_lang=lang_map.get(file_info.language),
    )
