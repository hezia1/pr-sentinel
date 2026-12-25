"""Tree-sitter powered Python AST analyzer implementing `LanguageASTAnalyzer`."""

from __future__ import annotations

import re
from pathlib import PurePosixPath

import tree_sitter
import tree_sitter_python

from pr_sentinel.mcp_servers.ast_impact.language_analyzer import (
    CallSite,
    ImportBinding,
    LanguageASTAnalyzer,
    ParsedFileAST,
)
from pr_sentinel.mcp_servers.ast_impact.models import SymbolDefinition, SymbolKind

_WHITESPACE_RE = re.compile(r"\s+")


def _node_text(node: tree_sitter.Node, source: bytes) -> str:
    return source[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _extract_signature(def_node: tree_sitter.Node, source: bytes) -> str:
    """Extract a concise single-line function/class header signature without its body."""
    body_node = def_node.child_by_field_name("body")
    end_byte = body_node.start_byte if body_node is not None else def_node.end_byte
    raw_header = source[def_node.start_byte : end_byte].decode("utf-8", errors="replace").strip()
    if raw_header.endswith(":"):
        raw_header = raw_header[:-1].strip()
    collapsed = _WHITESPACE_RE.sub(" ", raw_header)
    if len(collapsed) > 200:
        return f"{collapsed[:197]}..."
    return collapsed


def _resolve_relative_module(
    current_module: str,
    is_package_init: bool,
    dots: int,
    suffix: str,
) -> str:
    """Resolve Python relative imports (e.g. `from .models import X`) against current module."""
    parts = current_module.split(".") if current_module else []
    if not is_package_init and parts:
        parts = parts[:-1]
    ascend = max(0, dots - 1)
    base_parts = parts[: max(0, len(parts) - ascend)]
    if suffix:
        return ".".join([*base_parts, suffix]) if base_parts else suffix
    return ".".join(base_parts)


def _extract_dotted_name(node: tree_sitter.Node, source: bytes) -> tuple[str | None, str] | None:
    """Extract `(qualifier, callee_name)` from a call target AST node."""
    if node.type == "identifier":
        return None, _node_text(node, source)
    if node.type == "attribute":
        attr_node = node.child_by_field_name("attribute")
        obj_node = node.child_by_field_name("object")
        if attr_node is None:
            return None
        callee_name = _node_text(attr_node, source)
        qualifier = _extract_qualifier_chain(obj_node, source) if obj_node is not None else None
        return qualifier, callee_name
    return None


def _extract_qualifier_chain(node: tree_sitter.Node, source: bytes) -> str | None:
    if node.type == "identifier":
        return _node_text(node, source)
    if node.type == "attribute":
        text = _node_text(node, source)
        return text if len(text) <= 120 else None
    if node.type == "call":
        # e.g. `LocalGitLoader().load_diff(...)` -> extract `LocalGitLoader` as qualifier
        func_node = node.child_by_field_name("function")
        if func_node is not None:
            extracted = _extract_dotted_name(func_node, source)
            if extracted is not None:
                return extracted[1]
    return None


class PythonTreeSitterAnalyzer(LanguageASTAnalyzer):
    """Extracts Python symbols, imports, and call sites using `tree-sitter-python`."""

    def __init__(self) -> None:
        self._language = tree_sitter.Language(tree_sitter_python.language())

    @property
    def language_name(self) -> str:
        return "python"

    @property
    def file_extensions(self) -> frozenset[str]:
        return frozenset({".py", ".pyi"})

    def is_test_file(self, file_path: str) -> bool:
        pure = PurePosixPath(file_path)
        name = pure.name.lower()
        parts_lower = {part.lower() for part in pure.parts[:-1]}
        if name.startswith("test_") or name.endswith("_test.py"):
            return True
        return (
            bool(parts_lower & {"tests", "test"})
            and name not in {"__init__.py", "conftest.py"}
        )

    def parse_file(
        self,
        file_path: str,
        source_bytes: bytes,
        module_name: str,
    ) -> ParsedFileAST:
        parser = tree_sitter.Parser(self._language)
        tree = parser.parse(source_bytes)
        is_test_module = self.is_test_file(file_path)
        is_package_init = PurePosixPath(file_path).name == "__init__.py"

        symbols: list[SymbolDefinition] = []
        imports: list[ImportBinding] = []
        call_sites: list[CallSite] = []

        self._walk(
            node=tree.root_node,
            source=source_bytes,
            file_path=file_path,
            module_name=module_name,
            is_test_module=is_test_module,
            is_package_init=is_package_init,
            scope_stack=[],
            class_stack=[],
            symbols=symbols,
            imports=imports,
            call_sites=call_sites,
            pending_decorators=None,
            outer_start_line=None,
        )

        return ParsedFileAST(
            file_path=file_path,
            module_name=module_name,
            language=self.language_name,
            is_test_file=is_test_module,
            symbols=symbols,
            imports=imports,
            call_sites=call_sites,
        )

    def _walk(
        self,
        *,
        node: tree_sitter.Node,
        source: bytes,
        file_path: str,
        module_name: str,
        is_test_module: bool,
        is_package_init: bool,
        scope_stack: list[str],
        class_stack: list[str],
        symbols: list[SymbolDefinition],
        imports: list[ImportBinding],
        call_sites: list[CallSite],
        pending_decorators: list[str] | None,
        outer_start_line: int | None,
    ) -> None:
        node_type = node.type

        if node_type == "decorated_definition":
            decorators: list[str] = []
            definition_node: tree_sitter.Node | None = None
            for child in node.children:
                if child.type == "decorator":
                    decorators.append(_node_text(child, source).strip())
                    # Also collect call sites inside decorators (e.g. `@register(foo)`).
                    self._collect_calls_in_subtree(
                        node=child,
                        source=source,
                        enclosing=".".join(scope_stack) if scope_stack else "<module>",
                        call_sites=call_sites,
                    )
                elif child.type in {"function_definition", "class_definition"}:
                    definition_node = child
            if definition_node is not None:
                self._walk(
                    node=definition_node,
                    source=source,
                    file_path=file_path,
                    module_name=module_name,
                    is_test_module=is_test_module,
                    is_package_init=is_package_init,
                    scope_stack=scope_stack,
                    class_stack=class_stack,
                    symbols=symbols,
                    imports=imports,
                    call_sites=call_sites,
                    pending_decorators=decorators,
                    outer_start_line=node.start_point.row + 1,
                )
            return

        if node_type == "import_statement":
            self._parse_import_statement(node, source, imports)
            return

        if node_type == "import_from_statement":
            self._parse_import_from_statement(
                node, source, module_name, is_package_init, imports
            )
            return

        if node_type == "class_definition":
            name_node = node.child_by_field_name("name")
            if name_node is None:
                return
            class_name = _node_text(name_node, source)
            qualified_name = ".".join([*scope_stack, class_name])
            start_line = outer_start_line or (node.start_point.row + 1)
            end_line = node.end_point.row + 1

            symbols.append(
                SymbolDefinition(
                    name=class_name,
                    qualified_name=qualified_name,
                    kind="class",
                    file_path=file_path,
                    start_line=start_line,
                    end_line=end_line,
                    signature=_extract_signature(node, source),
                    parent_class=class_stack[-1] if class_stack else None,
                    decorators=pending_decorators or [],
                    is_test=is_test_module and class_name.startswith("Test"),
                )
            )

            # Inspect base classes and class body under this class scope
            body_node = node.child_by_field_name("body")
            if body_node is not None:
                next_scope = [*scope_stack, class_name]
                next_classes = [*class_stack, class_name]
                for child in body_node.children:
                    self._walk(
                        node=child,
                        source=source,
                        file_path=file_path,
                        module_name=module_name,
                        is_test_module=is_test_module,
                        is_package_init=is_package_init,
                        scope_stack=next_scope,
                        class_stack=next_classes,
                        symbols=symbols,
                        imports=imports,
                        call_sites=call_sites,
                        pending_decorators=None,
                        outer_start_line=None,
                    )
            return

        if node_type == "function_definition":
            name_node = node.child_by_field_name("name")
            if name_node is None:
                return
            func_name = _node_text(name_node, source)
            is_async = bool(node.children and node.children[0].type == "async")
            in_class = bool(class_stack) and (not scope_stack or scope_stack[-1] == class_stack[-1])
            kind: SymbolKind
            if in_class:
                kind = "async_method" if is_async else "method"
            else:
                kind = "async_function" if is_async else "function"

            qualified_name = ".".join([*scope_stack, func_name])
            start_line = outer_start_line or (node.start_point.row + 1)
            end_line = node.end_point.row + 1
            is_test_symbol = is_test_module and func_name.startswith("test_")

            symbols.append(
                SymbolDefinition(
                    name=func_name,
                    qualified_name=qualified_name,
                    kind=kind,
                    file_path=file_path,
                    start_line=start_line,
                    end_line=end_line,
                    signature=_extract_signature(node, source),
                    parent_class=class_stack[-1] if in_class else None,
                    decorators=pending_decorators or [],
                    is_test=is_test_symbol,
                )
            )

            body_node = node.child_by_field_name("body")
            if body_node is not None:
                next_scope = [*scope_stack, func_name]
                for child in body_node.children:
                    self._walk(
                        node=child,
                        source=source,
                        file_path=file_path,
                        module_name=module_name,
                        is_test_module=is_test_module,
                        is_package_init=is_package_init,
                        scope_stack=next_scope,
                        class_stack=class_stack,
                        symbols=symbols,
                        imports=imports,
                        call_sites=call_sites,
                        pending_decorators=None,
                        outer_start_line=None,
                    )
            return

        if node_type == "call":
            self._record_call_node(
                node=node,
                source=source,
                enclosing=".".join(scope_stack) if scope_stack else "<module>",
                call_sites=call_sites,
            )

        for child in node.children:
            self._walk(
                node=child,
                source=source,
                file_path=file_path,
                module_name=module_name,
                is_test_module=is_test_module,
                is_package_init=is_package_init,
                scope_stack=scope_stack,
                class_stack=class_stack,
                symbols=symbols,
                imports=imports,
                call_sites=call_sites,
                pending_decorators=None,
                outer_start_line=None,
            )

    def _collect_calls_in_subtree(
        self,
        *,
        node: tree_sitter.Node,
        source: bytes,
        enclosing: str,
        call_sites: list[CallSite],
    ) -> None:
        if node.type == "call":
            self._record_call_node(
                node=node,
                source=source,
                enclosing=enclosing,
                call_sites=call_sites,
            )
        for child in node.children:
            self._collect_calls_in_subtree(
                node=child,
                source=source,
                enclosing=enclosing,
                call_sites=call_sites,
            )

    def _record_call_node(
        self,
        *,
        node: tree_sitter.Node,
        source: bytes,
        enclosing: str,
        call_sites: list[CallSite],
    ) -> None:
        func_node = node.child_by_field_name("function")
        if func_node is None:
            return
        extracted = _extract_dotted_name(func_node, source)
        if extracted is None:
            return
        qualifier, callee_name = extracted
        expr = _WHITESPACE_RE.sub(" ", _node_text(node, source)).strip()
        if len(expr) > 120:
            expr = f"{expr[:117]}..."
        call_sites.append(
            CallSite(
                callee_name=callee_name,
                callee_qualifier=qualifier,
                expression=expr,
                line=node.start_point.row + 1,
                enclosing_qualified_name=enclosing,
            )
        )

    def _parse_import_statement(
        self,
        node: tree_sitter.Node,
        source: bytes,
        imports: list[ImportBinding],
    ) -> None:
        line = node.start_point.row + 1
        for child in node.children:
            if child.type == "dotted_name":
                mod = _node_text(child, source)
                alias = mod.split(".")[0]
                imports.append(
                    ImportBinding(module=mod, imported_name=None, alias=alias, line=line)
                )
            elif child.type == "aliased_import":
                name_node = child.child_by_field_name("name")
                alias_node = child.child_by_field_name("alias")
                if name_node is not None:
                    mod = _node_text(name_node, source)
                    alias = _node_text(alias_node, source) if alias_node else mod.split(".")[0]
                    imports.append(
                        ImportBinding(module=mod, imported_name=None, alias=alias, line=line)
                    )

    def _parse_import_from_statement(
        self,
        node: tree_sitter.Node,
        source: bytes,
        current_module: str,
        is_package_init: bool,
        imports: list[ImportBinding],
    ) -> None:
        line = node.start_point.row + 1
        module_node = node.child_by_field_name("module_name")
        if module_node is None:
            return

        if module_node.type == "relative_import":
            dots = 0
            suffix = ""
            for child in module_node.children:
                if child.type == "import_prefix":
                    dots = _node_text(child, source).count(".")
                elif child.type == "dotted_name":
                    suffix = _node_text(child, source)
            resolved_module = _resolve_relative_module(
                current_module, is_package_init, dots, suffix
            )
        else:
            resolved_module = _node_text(module_node, source)

        # Collect imported names after the `import` keyword
        seen_import_kw = False
        for child in node.children:
            if child.type == "import":
                seen_import_kw = True
                continue
            if not seen_import_kw:
                continue
            if child.type == "dotted_name":
                sym = _node_text(child, source)
                imports.append(
                    ImportBinding(
                        module=resolved_module,
                        imported_name=sym,
                        alias=sym,
                        line=line,
                    )
                )
            elif child.type == "aliased_import":
                name_node = child.child_by_field_name("name")
                alias_node = child.child_by_field_name("alias")
                if name_node is not None:
                    sym = _node_text(name_node, source)
                    alias = _node_text(alias_node, source) if alias_node else sym
                    imports.append(
                        ImportBinding(
                            module=resolved_module,
                            imported_name=sym,
                            alias=alias,
                            line=line,
                        )
                    )
            elif child.type == "wildcard_import":
                imports.append(
                    ImportBinding(
                        module=resolved_module,
                        imported_name="*",
                        alias="*",
                        line=line,
                    )
                )
