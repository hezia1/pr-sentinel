"""Pydantic schemas for `ast-impact-mcp` symbol extraction, call graphs, and test mapping."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

SymbolKind = Literal[
    "function",
    "async_function",
    "method",
    "async_method",
    "class",
    "module",
]
ImpactNodeRole = Literal["target", "caller", "test"]
EdgeConfidence = Literal["high", "medium"]


class DiffHunkRange(BaseModel):
    """Inclusive 1-based line interval representing a modified diff hunk in a file."""

    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)

    @model_validator(mode="after")
    def _validate_order(self) -> DiffHunkRange:
        if self.end_line < self.start_line:
            raise ValueError(
                f"end_line ({self.end_line}) must be >= start_line ({self.start_line})."
            )
        return self


class SymbolDefinition(BaseModel):
    """AST symbol definition extracted from a source file."""

    name: str
    qualified_name: str
    kind: SymbolKind
    file_path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    signature: str
    parent_class: str | None = None
    decorators: list[str] = Field(default_factory=list)
    is_test: bool = False


class ChangedSymbolsResult(BaseModel):
    """Structured output for `parse_changed_symbols`."""

    repo_path: str
    file_path: str
    language: str
    changed_symbols: list[SymbolDefinition] = Field(default_factory=list)
    module_level_changed_lines: list[int] = Field(default_factory=list)


class CallGraphNode(BaseModel):
    """Node in the cross-file impact call graph (compatible with React Flow visualization)."""

    id: str
    symbol: str
    qualified_name: str
    kind: SymbolKind
    role: ImpactNodeRole
    file_path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    signature: str
    depth: int = Field(ge=0)


class CallGraphEdge(BaseModel):
    """Directed edge from a caller symbol to a callee symbol at a concrete call site."""

    source: str
    target: str
    call_site_line: int = Field(ge=1)
    call_expression: str
    confidence: EdgeConfidence = "high"


class FindCallersResult(BaseModel):
    """Structured output for `find_callers`."""

    repo_path: str
    query_symbol: str
    max_depth: int = Field(ge=1)
    total_files_indexed: int = Field(ge=0)
    target_nodes: list[CallGraphNode] = Field(default_factory=list)
    nodes: list[CallGraphNode] = Field(default_factory=list)
    edges: list[CallGraphEdge] = Field(default_factory=list)
    truncated: bool = False


class RelatedTestMatch(BaseModel):
    """Test file and concrete pytest node IDs mapped to affected source files."""

    test_file: str
    test_functions: list[str] = Field(default_factory=list)
    match_reasons: list[str] = Field(default_factory=list)
    relevance_score: int = Field(default=0, ge=0)


class RelatedTestsResult(BaseModel):
    """Structured output for `locate_related_tests`."""

    repo_path: str
    affected_files: list[str] = Field(default_factory=list)
    related_tests: list[RelatedTestMatch] = Field(default_factory=list)
    pytest_targets: list[str] = Field(default_factory=list)
    unmatched_files: list[str] = Field(default_factory=list)
