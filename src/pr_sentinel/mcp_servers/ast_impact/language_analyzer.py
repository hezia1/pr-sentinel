"""Plugin abstraction for language-specific Tree-sitter AST analyzers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from pr_sentinel.mcp_servers.ast_impact.models import SymbolDefinition


@dataclass(frozen=True, slots=True)
class ImportBinding:
    """Normalized import statement binding in a parsed source file."""

    module: str
    imported_name: str | None
    alias: str
    line: int


@dataclass(frozen=True, slots=True)
class CallSite:
    """Function, method, or class invocation discovered inside an enclosing scope."""

    callee_name: str
    callee_qualifier: str | None
    expression: str
    line: int
    enclosing_qualified_name: str


@dataclass(slots=True)
class ParsedFileAST:
    """Language-agnostic AST summary for a single source file."""

    file_path: str
    module_name: str
    language: str
    is_test_file: bool
    symbols: list[SymbolDefinition] = field(default_factory=list)
    imports: list[ImportBinding] = field(default_factory=list)
    call_sites: list[CallSite] = field(default_factory=list)


class LanguageASTAnalyzer(ABC):
    """Plugin interface for multi-language AST parsing (Python first; extensible to TS/Go)."""

    @property
    @abstractmethod
    def language_name(self) -> str:
        """Canonical language identifier (e.g. `python`, `typescript`, `go`)."""

    @property
    @abstractmethod
    def file_extensions(self) -> frozenset[str]:
        """Lowercase file suffixes handled by this analyzer (e.g. `{'.py', '.pyi'}`)."""

    @abstractmethod
    def is_test_file(self, file_path: str) -> bool:
        """Return True if the repository-relative path represents a test module."""

    @abstractmethod
    def parse_file(
        self,
        file_path: str,
        source_bytes: bytes,
        module_name: str,
    ) -> ParsedFileAST:
        """Parse raw UTF-8 source bytes into symbols, imports, and call sites."""


class AnalyzerRegistry:
    """Registry routing source files by extension to registered language analyzers."""

    def __init__(self) -> None:
        self._by_extension: dict[str, LanguageASTAnalyzer] = {}
        self._by_language: dict[str, LanguageASTAnalyzer] = {}

    def register(self, analyzer: LanguageASTAnalyzer) -> None:
        self._by_language[analyzer.language_name] = analyzer
        for ext in analyzer.file_extensions:
            self._by_extension[ext.lower()] = analyzer

    def get_for_file(self, file_path: str) -> LanguageASTAnalyzer | None:
        suffix = PurePosixPath(file_path).suffix.lower()
        return self._by_extension.get(suffix)

    def get_by_language(self, language: str) -> LanguageASTAnalyzer | None:
        return self._by_language.get(language.lower())

    @property
    def supported_extensions(self) -> frozenset[str]:
        return frozenset(self._by_extension.keys())
