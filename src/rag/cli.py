"""Command line interface: `rag ingest`, `rag ask`, `rag status`."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from rag.config import get_settings
from rag.embeddings import EmbeddingError
from rag.generator import GenerationError
from rag.pipeline import RAGPipeline
from rag.store import StoreError

app = typer.Typer(add_completion=False, help="Ask questions about your documents.")
console = Console()
err = Console(stderr=True)


def _pipeline() -> RAGPipeline:
    try:
        return RAGPipeline.from_settings(get_settings())
    except StoreError as exc:
        err.print(f"[red]Index error:[/red] {exc}\nRun: [bold]rag ingest --rebuild[/bold]")
        raise typer.Exit(1) from exc


@app.callback()
def main(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING, format="%(levelname)s %(message)s"
    )


@app.command()
def ingest(
    docs_dir: Annotated[Path | None, typer.Argument(help="Defaults to RAG_DOCS_DIR")] = None,
    rebuild: Annotated[
        bool, typer.Option(help="Drop the index first (needed after changing chunk settings)")
    ] = False,
) -> None:
    """Index documents. Only new or changed files are re-embedded."""
    pipeline = _pipeline()
    try:
        with console.status("Indexing..."):
            report = pipeline.ingest(docs_dir, rebuild=rebuild)
    except EmbeddingError as exc:
        err.print(f"[red]Embedding failed:[/red] {exc}")
        raise typer.Exit(1) from exc

    for label, items, style in [
        ("added", report.added, "green"),
        ("updated", report.updated, "yellow"),
        ("removed", report.removed, "red"),
    ]:
        for source in items:
            console.print(f"  [{style}]{label:<8}[/{style}] {source}")
    for source, reason in report.failed.items():
        console.print(f"  [red]failed  [/red] {source}: {reason}")
    console.print(
        f"\n{len(report.added)} added, {len(report.updated)} updated, "
        f"{len(report.unchanged)} unchanged, {len(report.removed)} removed, "
        f"{len(report.failed)} failed — {report.chunks_written} chunks written, "
        f"{report.total_chunks} in index."
    )


@app.command()
def ask(
    question: Annotated[str, typer.Argument()],
    show_context: Annotated[
        bool, typer.Option("--show-context", help="Print retrieved passages and scores")
    ] = False,
) -> None:
    """Answer a question from the indexed documents, with citations."""
    pipeline = _pipeline()
    if pipeline.store.count() == 0:
        err.print("[yellow]Index is empty.[/yellow] Run: [bold]rag ingest[/bold]")
        raise typer.Exit(1)

    try:
        answer = pipeline.ask(question, on_token=lambda t: console.print(t, end="", markup=False))
    except (EmbeddingError, GenerationError) as exc:
        err.print(f"\n[red]Error:[/red] {exc}")
        raise typer.Exit(1) from exc
    console.print()

    if answer.citations:
        console.print("\n[bold]Sources[/bold]")
        for n, chunk in zip(answer.cited_numbers, answer.citations, strict=True):
            where = f" — {chunk.heading_path}" if chunk.heading_path else ""
            console.print(f"  [{n}] {chunk.citation}{where}", markup=False)
    elif not answer.refused:
        console.print("\n[yellow]Warning: the answer cites no sources — verify it.[/yellow]")

    if show_context:
        r = answer.retrieval
        note = " (below off-topic floor — LLM not called)" if answer.off_topic else ""
        table = Table(title=f"Retrieved passages{note}", show_lines=True)
        for col in ("#", "score", "source", "text"):
            table.add_column(col)
        for i, c in enumerate(r.candidates, start=1):
            used = "✓" if i in answer.cited_numbers else ""
            table.add_row(f"{i}{used}", f"{c.score:.3f}", c.citation, c.text[:200])
        console.print(table)

    console.print(f"[dim]{answer.latency_s:.1f}s[/dim]")


@app.command()
def status() -> None:
    """Show what is indexed and the active configuration."""
    s = get_settings()
    pipeline = _pipeline()
    sources = pipeline.store.indexed_sources()
    console.print(
        f"Collection [bold]{s.collection}[/bold] at {s.chroma_dir}: "
        f"{pipeline.store.count()} chunks from {len(sources)} files"
    )
    for source in sorted(sources):
        console.print(f"  {source}")
    console.print(
        f"\nLLM {s.llm_model} | embeddings {s.embed_model} | top_k {s.top_k} | "
        f"min_similarity {s.min_similarity} | chunk {s.chunk_size}/{s.chunk_overlap}"
    )
    console.print(f"Domain: {s.domain}")


if __name__ == "__main__":
    app()
