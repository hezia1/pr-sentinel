"""Cross-file Tree-sitter AST indexing, call graph traversal, and test mapping service."""

from __future__ import annotations

import os
import re
from collections import deque
from pathlib import Path, PurePosixPath

from pr_sentinel.mcp_servers.ast_impact.language_analyzer import (
    AnalyzerRegistry,
    CallSite,
    ImportBinding,
    ParsedFileAST,
)
from pr_sentinel.mcp_servers.ast_impact.models import (
    CallGraphEdge,
    CallGraphNode,
    ChangedSymbolsResult,
    DiffHunkRange,
    EdgeConfidence,
    FindCallersResult,
    ImpactNodeRole,
    RelatedTestMatch,
    RelatedTestsResult,
    SymbolDefinition,
)
from pr_sentinel.mcp_servers.ast_impact.python_analyzer import PythonTreeSitterAnalyzer

MAX_CALL_DEPTH = 5
MAX_GRAPH_NODES = 120
MAX_INDEXED_FILES = 5_000

_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        "node_modules",
        "dist",
        "build",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".eggs",
        ".pr_sentinel_data",
        "site-packages",
    }
)


class ASTImpactError(RuntimeError):
    """Raised when AST parsing, path validation, or impact graph indexing fails."""


def build_default_registry() -> AnalyzerRegistry:
    """Create an `AnalyzerRegistry` preloaded with supported language analyzers."""
    registry = AnalyzerRegistry()
    registry.register(PythonTreeSitterAnalyzer())
    return registry


def _normalize_repo_relative_path(file_path: str) -> str:
    cleaned = file_path.strip().replace("\\", "/")
    if not cleaned:
        raise ASTImpactError("file_path cannot be empty.")
    if cleaned.startswith("/") or re.match(r"^[A-Za-z]:", cleaned):
        raise ASTImpactError(
            f"file_path must be relative to the repository root, got '{file_path}'."
        )
    parts = PurePosixPath(cleaned).parts
    if ".." in parts:
        raise ASTImpactError(
            f"Path traversal ('..') is not allowed in file_path: '{file_path}'."
        )
    normalized = "/".join(part for part in parts if part not in {"", "."})
    if not normalized:
        raise ASTImpactError(f"Invalid repository-relative file_path: '{file_path}'.")
    return normalized


def _validate_repo_dir(repo_path: str | Path) -> Path:
    resolved = Path(repo_path).expanduser().resolve()
    if not resolved.exists() or not resolved.is_dir():
        raise ASTImpactError(f"Repository directory does not exist: {resolved}")
    return resolved


def infer_python_module_name(rel_path: str) -> str:
    """Infer dotted Python module name from a repo-relative POSIX path (handles `src/` layout)."""
    parts = list(PurePosixPath(rel_path).parts)
    if parts and parts[0] in {"src", "lib"} and len(parts) > 1:
        parts = parts[1:]
    if not parts:
        return ""
    last = parts[-1]
    if last.endswith(".pyi"):
        parts[-1] = last[:-4]
    elif last.endswith(".py"):
        parts[-1] = last[:-3]
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _node_id(file_path: str, qualified_name: str) -> str:
    return f"{file_path}::{qualified_name}"


def _module_matches_import(target_module: str, imported_module: str) -> bool:
    """Return True if `imported_module` matches `target_module` or is a parent package of it."""
    if not target_module or not imported_module:
        return False
    return target_module == imported_module or target_module.startswith(f"{imported_module}.")


def _match_call_site_to_target(
    *,
    call_site: CallSite,
    caller_ast: ParsedFileAST,
    target_symbol: SymbolDefinition,
    target_module: str,
) -> EdgeConfidence | None:
    """Determine if a `CallSite` invokes `target_symbol` and return match confidence."""
    target_name = target_symbol.name
    parent_class = target_symbol.parent_class
    same_file = caller_ast.file_path == target_symbol.file_path

    # 1. Same-file calls
    if same_file:
        if parent_class is None:
            if call_site.callee_qualifier is None and call_site.callee_name == target_name:
                return "high"
            return None
        # Method call on self/cls/ClassName inside the same file
        if call_site.callee_name == target_name and call_site.callee_qualifier in {
            "self",
            "cls",
            parent_class,
        }:
            return "high"
        # Method call on another instance variable in the same file
        if call_site.callee_name == target_name and call_site.callee_qualifier is not None:
            return "medium"
        return None

    # 2. Cross-file import-guided resolution
    imports: list[ImportBinding] = caller_ast.imports
    if parent_class is None:
        # Top-level function or class
        if call_site.callee_qualifier is None:
            for imp in imports:
                if (
                    imp.imported_name == target_name
                    and imp.alias == call_site.callee_name
                    and _module_matches_import(target_module, imp.module)
                ):
                    return "high"
                if (
                    imp.imported_name == "*"
                    and call_site.callee_name == target_name
                    and _module_matches_import(target_module, imp.module)
                ):
                    return "medium"
            return None

        # Qualified module call: `mod.func()` or `pkg.mod.func()`
        if call_site.callee_name == target_name:
            qual = call_site.callee_qualifier
            for imp in imports:
                if imp.imported_name is None:
                    # `import pkg.mod` or `import pkg.mod as alias`
                    if (qual == imp.alias or qual == imp.module) and _module_matches_import(
                        target_module, imp.module
                    ):
                        return "high"
                else:
                    # `from pkg import mod` -> `mod.func()`
                    full_imported = (
                        f"{imp.module}.{imp.imported_name}"
                        if imp.module
                        else imp.imported_name
                    )
                    if qual == imp.alias and _module_matches_import(target_module, full_imported):
                        return "high"
        return None

    # 3. Cross-file method call (`parent_class` is set)
    if call_site.callee_name != target_name or call_site.callee_qualifier is None:
        return None

    imported_class_aliases: set[str] = set()
    imports_target_module = False
    for imp in imports:
        if imp.imported_name == parent_class and _module_matches_import(target_module, imp.module):
            imported_class_aliases.add(imp.alias)
            imports_target_module = True
        elif imp.imported_name is None and _module_matches_import(target_module, imp.module):
            imports_target_module = True
        elif imp.imported_name is not None:
            full_imported = f"{imp.module}.{imp.imported_name}" if imp.module else imp.imported_name
            if _module_matches_import(target_module, full_imported):
                imports_target_module = True

    if call_site.callee_qualifier in imported_class_aliases or (
        call_site.callee_qualifier == parent_class and imports_target_module
    ):
        return "high"
    if imports_target_module:
        return "medium"
    return None


def _symbol_to_graph_node(
    sym: SymbolDefinition,
    *,
    role: ImpactNodeRole,
    depth: int,
) -> CallGraphNode:
    return CallGraphNode(
        id=_node_id(sym.file_path, sym.qualified_name),
        symbol=sym.name,
        qualified_name=sym.qualified_name,
        kind=sym.kind,
        role=role,
        file_path=sym.file_path,
        start_line=sym.start_line,
        end_line=sym.end_line,
        signature=sym.signature,
        depth=depth,
    )


def _to_pytest_node_id(test_file: str, qualified_name: str) -> str:
    return f"{test_file}::{qualified_name.replace('.', '::')}"


class ASTImpactService:
    """Indexes repository ASTs and answers symbol, call-chain, and test-mapping queries."""

    def __init__(self, registry: AnalyzerRegistry | None = None) -> None:
        self._registry = registry or build_default_registry()
        # Cache keyed by (absolute_file_path, mtime_ns, size_bytes) -> ParsedFileAST
        self._file_cache: dict[tuple[str, int, int], ParsedFileAST] = {}

    def _parse_single_file(self, repo_root: Path, rel_path: str) -> ParsedFileAST:
        analyzer = self._registry.get_for_file(rel_path)
        if analyzer is None:
            supported = ", ".join(sorted(self._registry.supported_extensions))
            raise ASTImpactError(
                f"Unsupported file extension for '{rel_path}'. Supported extensions: {supported}"
            )

        abs_path = (repo_root / rel_path).resolve()
        try:
            abs_path.relative_to(repo_root)
        except ValueError as exc:
            raise ASTImpactError(
                f"Resolved file path escapes repository root: '{rel_path}'."
            ) from exc

        if not abs_path.is_file():
            raise ASTImpactError(f"File does not exist in repository: '{rel_path}'.")

        stat = abs_path.stat()
        cache_key = (str(abs_path), stat.st_mtime_ns, stat.st_size)
        cached = self._file_cache.get(cache_key)
        if cached is not None:
            return cached

        source_bytes = abs_path.read_bytes()
        module_name = infer_python_module_name(rel_path)
        parsed = analyzer.parse_file(
            file_path=rel_path,
            source_bytes=source_bytes,
            module_name=module_name,
        )
        self._file_cache[cache_key] = parsed
        return parsed

    def _index_repository(self, repo_root: Path) -> list[ParsedFileAST]:
        supported_exts = self._registry.supported_extensions
        indexed: list[ParsedFileAST] = []

        for dirpath, dirnames, filenames in os.walk(repo_root):
            dirnames[:] = sorted(
                d for d in dirnames if d not in _IGNORED_DIRS and not d.endswith(".egg-info")
            )
            for filename in sorted(filenames):
                suffix = PurePosixPath(filename).suffix.lower()
                if suffix not in supported_exts:
                    continue
                abs_file = Path(dirpath) / filename
                rel_posix = abs_file.relative_to(repo_root).as_posix()
                try:
                    indexed.append(self._parse_single_file(repo_root, rel_posix))
                except OSError:
                    continue
                if len(indexed) >= MAX_INDEXED_FILES:
                    return indexed
        return indexed

    def parse_changed_symbols(
        self,
        repo_path: str | Path,
        file_path: str,
        diff_hunks: list[DiffHunkRange],
    ) -> ChangedSymbolsResult:
        """Identify AST symbols (functions, methods, classes) intersecting diff hunk line ranges."""
        if not diff_hunks:
            raise ASTImpactError("diff_hunks must contain at least one {start_line, end_line}.")

        repo_root = _validate_repo_dir(repo_path)
        rel_path = _normalize_repo_relative_path(file_path)
        parsed = self._parse_single_file(repo_root, rel_path)

        changed_lines: set[int] = set()
        for hunk in diff_hunks:
            changed_lines.update(range(hunk.start_line, hunk.end_line + 1))

        # First locate overlapping methods/functions (innermost concrete definitions)
        non_class_symbols = [sym for sym in parsed.symbols if sym.kind != "class"]
        class_symbols = [sym for sym in parsed.symbols if sym.kind == "class"]

        matched: list[SymbolDefinition] = []
        covered_by_functions: set[int] = set()
        for sym in non_class_symbols:
            sym_lines = set(range(sym.start_line, sym.end_line + 1))
            if changed_lines & sym_lines:
                matched.append(sym)
                covered_by_functions.update(changed_lines & sym_lines)

        # Include a class only if lines in the class outside any matched method were modified
        covered_by_all: set[int] = set(covered_by_functions)
        for cls_sym in class_symbols:
            cls_lines = set(range(cls_sym.start_line, cls_sym.end_line + 1))
            cls_changed = changed_lines & cls_lines
            if not cls_changed:
                continue
            covered_by_all.update(cls_changed)
            if cls_changed - covered_by_functions:
                matched.append(cls_sym)

        matched.sort(key=lambda item: (item.start_line, item.end_line))
        module_level_lines = sorted(changed_lines - covered_by_all)

        return ChangedSymbolsResult(
            repo_path=str(repo_root),
            file_path=rel_path,
            language=parsed.language,
            changed_symbols=matched,
            module_level_changed_lines=module_level_lines,
        )

    def _resolve_target_symbols(
        self,
        indexed_files: list[ParsedFileAST],
        symbol_name: str,
        file_path_filter: str | None,
    ) -> list[tuple[SymbolDefinition, str]]:
        query = symbol_name.strip()
        if not query:
            raise ASTImpactError("symbol_name cannot be empty.")

        exact_matches: list[tuple[SymbolDefinition, str]] = []
        short_matches: list[tuple[SymbolDefinition, str]] = []

        for file_ast in indexed_files:
            if file_path_filter is not None and file_ast.file_path != file_path_filter:
                continue
            for sym in file_ast.symbols:
                fqn_with_mod = (
                    f"{file_ast.module_name}.{sym.qualified_name}"
                    if file_ast.module_name
                    else sym.qualified_name
                )
                if query in {sym.qualified_name, fqn_with_mod}:
                    exact_matches.append((sym, file_ast.module_name))
                elif query == sym.name:
                    short_matches.append((sym, file_ast.module_name))

        return exact_matches or short_matches

    def find_callers(
        self,
        repo_path: str | Path,
        symbol_name: str,
        *,
        max_depth: int = 2,
        file_path: str | None = None,
    ) -> FindCallersResult:
        """Build a 1..N hop cross-file reverse call graph for `symbol_name`."""
        if max_depth < 1 or max_depth > MAX_CALL_DEPTH:
            raise ASTImpactError(
                f"max_depth must be between 1 and {MAX_CALL_DEPTH}, got {max_depth}."
            )

        repo_root = _validate_repo_dir(repo_path)
        file_filter = (
            _normalize_repo_relative_path(file_path) if file_path and file_path.strip() else None
        )
        indexed_files = self._index_repository(repo_root)
        targets = self._resolve_target_symbols(indexed_files, symbol_name, file_filter)

        if not targets:
            scope_hint = f" in '{file_filter}'" if file_filter else ""
            raise ASTImpactError(
                f"Symbol '{symbol_name}' was not found{scope_hint} "
                f"(indexed {len(indexed_files)} files)."
            )

        # Build fast lookup from (file_path, qualified_name) -> SymbolDefinition
        symbol_lookup: dict[tuple[str, str], SymbolDefinition] = {}
        ast_by_file: dict[str, ParsedFileAST] = {}
        for file_ast in indexed_files:
            ast_by_file[file_ast.file_path] = file_ast
            for sym in file_ast.symbols:
                symbol_lookup[(file_ast.file_path, sym.qualified_name)] = sym

        nodes_by_id: dict[str, CallGraphNode] = {}
        target_nodes: list[CallGraphNode] = []
        edges: list[CallGraphEdge] = []
        seen_edges: set[tuple[str, str, int]] = set()
        queue: deque[tuple[SymbolDefinition, str, int]] = deque()

        for sym, mod_name in targets:
            node = _symbol_to_graph_node(sym, role="target", depth=0)
            if node.id not in nodes_by_id:
                nodes_by_id[node.id] = node
                target_nodes.append(node)
                queue.append((sym, mod_name, 0))

        truncated = False
        while queue:
            current_sym, current_mod, depth = queue.popleft()
            if depth >= max_depth:
                continue

            current_id = _node_id(current_sym.file_path, current_sym.qualified_name)

            for file_ast in indexed_files:
                for call_site in file_ast.call_sites:
                    confidence = _match_call_site_to_target(
                        call_site=call_site,
                        caller_ast=file_ast,
                        target_symbol=current_sym,
                        target_module=current_mod,
                    )
                    if confidence is None:
                        continue

                    enclosing_sym = symbol_lookup.get(
                        (file_ast.file_path, call_site.enclosing_qualified_name)
                    )
                    if enclosing_sym is not None:
                        caller_id = _node_id(enclosing_sym.file_path, enclosing_sym.qualified_name)
                        if caller_id == current_id:
                            # Skip direct self-recursion edge cluttering impact callers
                            continue
                        caller_role: ImpactNodeRole = (
                            "test" if (file_ast.is_test_file or enclosing_sym.is_test) else "caller"
                        )
                        caller_node = _symbol_to_graph_node(
                            enclosing_sym,
                            role=caller_role,
                            depth=depth + 1,
                        )
                    else:
                        # Top-level module call site
                        mod_qname = "<module>"
                        caller_id = _node_id(file_ast.file_path, mod_qname)
                        caller_role = "test" if file_ast.is_test_file else "caller"
                        caller_node = CallGraphNode(
                            id=caller_id,
                            symbol=file_ast.module_name or PurePosixPath(file_ast.file_path).stem,
                            qualified_name=mod_qname,
                            kind="module",
                            role=caller_role,
                            file_path=file_ast.file_path,
                            start_line=call_site.line,
                            end_line=call_site.line,
                            signature=f"module {file_ast.module_name or file_ast.file_path}",
                            depth=depth + 1,
                        )

                    if caller_id not in nodes_by_id:
                        if len(nodes_by_id) >= MAX_GRAPH_NODES:
                            truncated = True
                            break
                        nodes_by_id[caller_id] = caller_node
                        # Expand non-test function/method callers to next hop
                        if enclosing_sym is not None and caller_role != "test":
                            queue.append((enclosing_sym, file_ast.module_name, depth + 1))

                    edge_key = (caller_id, current_id, call_site.line)
                    if edge_key not in seen_edges:
                        seen_edges.add(edge_key)
                        edges.append(
                            CallGraphEdge(
                                source=caller_id,
                                target=current_id,
                                call_site_line=call_site.line,
                                call_expression=call_site.expression,
                                confidence=confidence,
                            )
                        )
                if truncated:
                    break
            if truncated:
                break

        sorted_nodes = sorted(
            nodes_by_id.values(),
            key=lambda n: (n.depth, n.file_path, n.start_line),
        )
        sorted_edges = sorted(edges, key=lambda e: (e.source, e.target, e.call_site_line))

        return FindCallersResult(
            repo_path=str(repo_root),
            query_symbol=symbol_name,
            max_depth=max_depth,
            total_files_indexed=len(indexed_files),
            target_nodes=target_nodes,
            nodes=sorted_nodes,
            edges=sorted_edges,
            truncated=truncated,
        )

    def locate_related_tests(
        self,
        repo_path: str | Path,
        affected_files: list[str],
        *,
        changed_symbols: list[str] | None = None,
    ) -> RelatedTestsResult:
        """Map affected source files to relevant test files and concrete pytest node IDs."""
        if not affected_files:
            raise ASTImpactError("affected_files must contain at least one relative file path.")

        repo_root = _validate_repo_dir(repo_path)
        normalized_affected: list[str] = []
        seen_input: set[str] = set()
        for raw_file in affected_files:
            rel = _normalize_repo_relative_path(raw_file)
            if rel not in seen_input:
                seen_input.add(rel)
                normalized_affected.append(rel)

        indexed_files = self._index_repository(repo_root)
        ast_by_file = {item.file_path: item for item in indexed_files}
        test_files = [item for item in indexed_files if item.is_test_file]

        # Collect module names, stems, and defined symbol names per affected source file
        affected_meta: dict[str, tuple[str, str, set[str]]] = {}
        explicit_symbols = {s.strip() for s in (changed_symbols or []) if s.strip()}

        for rel_file in normalized_affected:
            file_ast = ast_by_file.get(rel_file)
            mod_name = file_ast.module_name if file_ast else infer_python_module_name(rel_file)
            stem = PurePosixPath(rel_file).stem.lower()
            defined_syms = (
                {sym.name for sym in file_ast.symbols if not sym.name.startswith("_")}
                if file_ast
                else set()
            )
            affected_meta[rel_file] = (mod_name, stem, defined_syms)

        matches_by_test: dict[str, tuple[int, set[str], set[str]]] = {}
        matched_affected_files: set[str] = set()

        # If an affected file itself is a test file, include its test functions directly
        for rel_file in normalized_affected:
            file_ast = ast_by_file.get(rel_file)
            if file_ast is not None and file_ast.is_test_file:
                matched_affected_files.add(rel_file)
                fn_ids = {
                    _to_pytest_node_id(rel_file, sym.qualified_name)
                    for sym in file_ast.symbols
                    if sym.is_test and sym.kind != "class"
                }
                matches_by_test[rel_file] = (10, {"affected file is a test module"}, fn_ids)

        for test_ast in test_files:
            existing_match = matches_by_test.get(test_ast.file_path)
            score = existing_match[0] if existing_match is not None else 0
            reasons: set[str] = set(existing_match[1]) if existing_match is not None else set()
            targeted_test_nodes: set[str] = (
                set(existing_match[2]) if existing_match is not None else set()
            )
            test_stem = PurePosixPath(test_ast.file_path).stem.lower()

            test_func_by_qname = {
                sym.qualified_name: sym
                for sym in test_ast.symbols
                if sym.is_test and sym.kind != "class"
            }

            for src_file, (src_mod, src_stem, src_syms) in affected_meta.items():
                if src_file == test_ast.file_path:
                    continue
                file_matched = False

                # Signal 1: AST import match (direct module or package re-export of defined symbol)
                for imp in test_ast.imports:
                    direct_mod_match = _module_matches_import(src_mod, imp.module) and (
                        imp.imported_name is None
                        or imp.module == src_mod
                        or (imp.imported_name in src_syms)
                        or (imp.imported_name == PurePosixPath(src_file).stem)
                    )
                    if direct_mod_match:
                        score += 5
                        reasons.add(f"imports {src_mod or src_file}")
                        file_matched = True
                        break

                # Signal 2: Filename convention match (e.g. `diff_parser.py` -> `test_diff_parser`)
                if src_stem and src_stem != "__init__" and (
                    test_stem == f"test_{src_stem}"
                    or test_stem == f"{src_stem}_test"
                    or f"_{src_stem}" in test_stem
                    or f"{src_stem}_" in test_stem
                ):
                    score += 2
                    reasons.add(f"filename matches '{src_stem}'")
                    file_matched = True

                # Signal 3: Specific test functions calling symbols from affected file
                target_syms = explicit_symbols or src_syms
                if file_matched and target_syms:
                    for call_site in test_ast.call_sites:
                        if call_site.callee_name in target_syms:
                            enclosing_test = test_func_by_qname.get(
                                call_site.enclosing_qualified_name
                            )
                            if enclosing_test is not None:
                                targeted_test_nodes.add(
                                    _to_pytest_node_id(
                                        test_ast.file_path,
                                        enclosing_test.qualified_name,
                                    )
                                )
                                score += 3
                                reasons.add(f"calls {call_site.callee_name}")

                if file_matched:
                    matched_affected_files.add(src_file)

            if score > 0:
                if not targeted_test_nodes:
                    # Fall back to all concrete test functions in the matched test file
                    targeted_test_nodes = {
                        _to_pytest_node_id(test_ast.file_path, sym.qualified_name)
                        for sym in test_func_by_qname.values()
                    }
                matches_by_test[test_ast.file_path] = (score, reasons, targeted_test_nodes)

        related_matches: list[RelatedTestMatch] = [
            RelatedTestMatch(
                test_file=test_file,
                test_functions=sorted(fn_ids),
                match_reasons=sorted(reasons),
                relevance_score=score,
            )
            for test_file, (score, reasons, fn_ids) in matches_by_test.items()
        ]
        related_matches.sort(key=lambda item: (-item.relevance_score, item.test_file))

        pytest_targets: list[str] = []
        seen_targets: set[str] = set()
        for match in related_matches:
            targets_for_file = match.test_functions or [match.test_file]
            for target in targets_for_file:
                if target not in seen_targets:
                    seen_targets.add(target)
                    pytest_targets.append(target)

        unmatched = [f for f in normalized_affected if f not in matched_affected_files]

        return RelatedTestsResult(
            repo_path=str(repo_root),
            affected_files=normalized_affected,
            related_tests=related_matches,
            pytest_targets=pytest_targets,
            unmatched_files=unmatched,
        )
