import json
import os
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

# ── .env loader (no external dep) ────────────────────────────────────────────

def _load_dotenv() -> None:
    env_file = Path(__file__).parent / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


_load_dotenv()

from contextslim.cache import SemanticCache
from contextslim.injector import FileInjector
from contextslim.slim import ContextSlim
from contextslim.token_counter import count_messages, estimate_tokens

console = Console(legacy_windows=False)


# ── helpers ───────────────────────────────────────────────────────────────────

def _load_messages(path_or_stdin: str | None) -> list[dict]:
    if path_or_stdin and path_or_stdin != "-":
        text = Path(path_or_stdin).read_text(encoding="utf-8")
    else:
        text = sys.stdin.read()
    data = json.loads(text)
    if not isinstance(data, list):
        raise click.ClickException("Input must be a JSON array of message objects.")
    return data


def _token_bar(before: int, after: int, width: int = 40) -> str:
    pct = after / before if before else 1.0
    filled = round(pct * width)
    bar = "█" * filled + "░" * (width - filled)
    return bar


# ── CLI group ─────────────────────────────────────────────────────────────────

@click.group()
def cli() -> None:
    """ContextSlim — token-cost middleware for Claude conversations.

    \b
    Commands:
      slim     Prune stale turns and optionally compress history
      cache    Inspect or clear the semantic response cache
      inject   Rank file chunks by relevance to a query
      demo     Self-contained walkthrough of all four features
    """


# ── slim command ──────────────────────────────────────────────────────────────

@cli.command()
@click.argument("input_file", default="-", metavar="[FILE|-]")
@click.option("--query", "-q", default=None, help="Current task description (used as similarity reference).")
@click.option("--no-prune", is_flag=True, help="Skip stale-turn pruning.")
@click.option("--compress", is_flag=True, help="Compress old history via Claude Haiku (makes an API call).")
@click.option("--no-cache", is_flag=True, help="Disable semantic cache lookup.")
@click.option("--dry-run", is_flag=True, help="Show token savings without modifying anything.")
@click.option("--output", "-o", default=None, metavar="FILE", help="Write result to FILE instead of stdout.")
@click.option("--stale-threshold", default=0.30, show_default=True, type=float,
              help="Cosine similarity below this → stale turn.")
@click.option("--keep-recent", default=3, show_default=True, type=int,
              help="Always keep the last N non-system turns.")
def slim(
    input_file: str,
    query: str | None,
    no_prune: bool,
    compress: bool,
    no_cache: bool,
    dry_run: bool,
    output: str | None,
    stale_threshold: float,
    keep_recent: int,
) -> None:
    """Slim a conversation JSON file.

    \b
    Reads a Claude-format message list (JSON array), applies the selected
    optimisations, then writes the result.

    \b
    Examples:
      contextslim slim convo.json --dry-run
      contextslim slim convo.json --query "fix the auth bug" --compress -o slim.json
      cat convo.json | contextslim slim - --dry-run
    """
    try:
        messages = _load_messages(input_file)
    except (json.JSONDecodeError, OSError) as exc:
        raise click.ClickException(str(exc))

    cs = ContextSlim(stale_threshold=stale_threshold, keep_recent=keep_recent)

    slimmed, stats = cs.process(
        messages,
        query=query,
        prune=not no_prune,
        compress=compress,
        use_cache=not no_cache,
        dry_run=dry_run,
    )

    # ── report ────────────────────────────────────────────────────────────────
    if stats.cache_hit:
        console.print(f"[bold green]Cache HIT[/bold green] "
                      f"(similarity {stats.cache_similarity:.2f}) — no API call needed.")
        return

    before = stats.original_tokens
    after = stats.slimmed_tokens
    saved = stats.tokens_saved

    console.print()
    console.print(f"[bold]Original:[/bold]  {before:>6,} tokens  ({len(messages)} turns)")

    if stats.turns_pruned:
        console.print(f"[cyan]Pruned:[/cyan]    {stats.turns_pruned} stale turn(s) removed")

    if stats.compressed:
        console.print(f"[cyan]Compressed:[/cyan] old history → summary "
                      f"(saved ~{stats.compression_tokens_saved:,} tokens)")

    console.print(f"[bold]After slim:[/bold] {after:>6,} tokens  "
                  f"[green]−{saved:,} ({stats.savings_pct:.1f}%)[/green]")
    console.print(f"           {_token_bar(before, after)}")

    if dry_run:
        console.print("[dim]Dry-run — no files written, cache unchanged.[/dim]")
        return

    result_json = json.dumps(slimmed, indent=2, ensure_ascii=False)
    if output:
        Path(output).write_text(result_json, encoding="utf-8")
        console.print(f"[dim]Written to {output}[/dim]")
    else:
        click.echo(result_json)


# ── cache commands ────────────────────────────────────────────────────────────

@cli.group()
def cache() -> None:
    """Inspect or manage the semantic response cache."""


@cache.command("stats")
def cache_stats() -> None:
    """Show cache size and location."""
    sc = SemanticCache()
    s = sc.stats()
    console.print(f"[bold]Cache file:[/bold]  {s['cache_file']}")
    console.print(f"[bold]Entries:[/bold]     {s['entries']}")
    console.print(f"[bold]Size:[/bold]        {s['size_bytes']:,} bytes")


@cache.command("clear")
@click.confirmation_option(prompt="Clear all cached entries?")
def cache_clear() -> None:
    """Delete all cached prompt/response pairs."""
    sc = SemanticCache()
    n = sc.clear()
    console.print(f"Cleared {n} cached entries.")


# ── inject command ────────────────────────────────────────────────────────────

@cli.command()
@click.option("--query", "-q", required=True, help="The current task or question.")
@click.argument("files", nargs=-1, required=True, type=click.Path())
@click.option("--top-k", default=5, show_default=True, type=int,
              help="Number of chunks to return.")
@click.option("--context-block", is_flag=True,
              help="Output a formatted context block ready to paste into a prompt.")
def inject(query: str, files: tuple[str, ...], top_k: int, context_block: bool) -> None:
    """Rank file chunks by relevance to QUERY and show the top-K.

    \b
    Examples:
      contextslim inject -q "fix auth bug" src/auth.py src/user.py src/api.py
      contextslim inject -q "ATO control AC-2" *.md --top-k 3 --context-block
    """
    fi = FileInjector(top_k=top_k)
    paths = [Path(f) for f in files]
    results = fi.rank(query, paths, top_k=top_k)

    if not results:
        console.print("[yellow]No chunks found in the provided files.[/yellow]")
        return

    if context_block:
        block = fi.build_context_block(query, paths, top_k=top_k)
        click.echo(block)
        return

    table = Table(title=f"Top {len(results)} chunks for: \"{query}\"", show_lines=True)
    table.add_column("Rank", width=5, style="dim")
    table.add_column("Source", style="cyan")
    table.add_column("Score", width=7)
    table.add_column("Preview")

    for rank, (label, chunk, score) in enumerate(results, 1):
        preview = chunk[:120].replace("\n", " ")
        table.add_row(str(rank), label, f"{score:.3f}", preview)

    console.print(table)


# ── demo command ──────────────────────────────────────────────────────────────

_DEMO_CONVO = [
    {
        "role": "system",
        "content": (
            "You are a defense compliance expert specializing in NIST 800-53 RMF "
            "processes and ATO preparation for DoD information systems."
        ),
    },
    {
        "role": "user",
        "content": "What is a System Security Plan and why does it matter for ATO?",
    },
    {
        "role": "assistant",
        "content": (
            "A System Security Plan (SSP) is the central artifact in the NIST RMF process. "
            "It documents the security controls implemented for a system and serves as the "
            "primary evidence package reviewed by the Authorizing Official (AO) before granting "
            "an Authority to Operate (ATO). Without an SSP, there is no ATO."
        ),
    },
    {
        "role": "user",
        "content": "Can you explain FIPS 199 security categorization?",
    },
    {
        "role": "assistant",
        "content": (
            "FIPS 199 categorizes information systems by the potential impact of a security "
            "breach on confidentiality, integrity, and availability (CIA). Each dimension is "
            "rated LOW, MODERATE, or HIGH. The overall system categorization is the high-water "
            "mark across all three. Most DoD systems land at MODERATE or HIGH, which determines "
            "the applicable NIST 800-53 control baseline."
        ),
    },
    {
        "role": "user",
        "content": "What are the six steps in the Risk Management Framework?",
    },
    {
        "role": "assistant",
        "content": (
            "The RMF has six steps: (1) Categorize — FIPS 199 impact rating. "
            "(2) Select — choose the baseline control set. (3) Implement — deploy controls. "
            "(4) Assess — test and evaluate controls. (5) Authorize — AO reviews and grants ATO. "
            "(6) Monitor — continuous monitoring throughout the system lifecycle."
        ),
    },
    {
        "role": "user",
        "content": "How often do continuous monitoring reports need to be submitted?",
    },
    {
        "role": "assistant",
        "content": (
            "Continuous monitoring frequency depends on the system's risk posture and the AO's "
            "requirements. NIST SP 800-137 recommends monitoring frequencies tied to control "
            "volatility — high-volatility controls (e.g., vulnerability scans) typically monthly, "
            "lower-volatility controls quarterly or annually. The ATO package should specify the "
            "agreed monitoring cadence explicitly."
        ),
    },
    {
        "role": "user",
        "content": "Now I want to focus on control AC-2 Account Management. "
                   "What are the mandatory SSP documentation fields?",
    },
    {
        "role": "assistant",
        "content": (
            "For AC-2 Account Management, the SSP must document: (1) Control Statement — "
            "verbatim NIST text plus tailoring decisions. (2) Implementation Status — "
            "Implemented / Planned / Not Applicable. (3) Responsible Entities — which team "
            "owns the control. (4) Implementation Description — how accounts are created, "
            "enabled, modified, disabled, and removed. (5) Evidence Pointers — references to "
            "screenshots, tool outputs, or policies that prove the control is in place."
        ),
    },
    {
        "role": "user",
        "content": "How do I provide evidence of AC-2 compliance for a cloud system hosted on AWS GovCloud?",
    },
]

_DEMO_QUERY = "AC-2 account management compliance evidence cloud AWS GovCloud"

_DEMO_FILES_CONTENT = {
    "ac2_policy.md": """\
# AC-2 Account Management Policy

## Scope
Applies to all AWS GovCloud workloads under the DoD ATO boundary.

## Account Lifecycle
All accounts must be provisioned via IAM Identity Center. No local IAM users permitted.

Service accounts require a named owner and quarterly review.

## Evidence Requirements
Quarterly account review exports from IAM Access Analyzer.
AWS Config rule: iam-no-inline-policy. CloudTrail logs retained 12 months.

## Separation of Duties
Privileged accounts (AdministratorAccess) require MFA and a separate account from daily-use credentials.
""",
    "nist_controls.md": """\
# NIST 800-53 Rev 5 — Selected Controls

## AC-1 Policy and Procedures
Organizations must establish, document, disseminate, and review access control policy.

## AC-2 Account Management
The organization manages information system accounts, including establishing, activating,
modifying, reviewing, disabling, and removing accounts.

Enhancement AC-2(1): Automated system account management.
Enhancement AC-2(3): Disable inactive accounts after 35 days.
Enhancement AC-2(4): Automated audit actions — log creation, modification, removal.

## AC-3 Access Enforcement
The information system enforces approved authorizations for logical access.

## CA-7 Continuous Monitoring
Develop a continuous monitoring strategy and implement a continuous monitoring program.
""",
    "README.md": """\
# ATO Accelerator

A FastAPI web app that helps defense contractors work through ATO under NIST 800-53.

## What it does
- Ingests system descriptions
- Auto-categorizes via FIPS 199
- Maps to the applicable control baseline
- Drafts SSP narratives for individual controls

## Tech stack
FastAPI, Claude Haiku, NIST 800-53 library, SQLAlchemy, SQLite, Jinja2.

## DEMO_MODE
When DEMO_MODE=True, pre-baked narratives are returned instead of live Claude calls.
""",
}


@cli.command()
def demo() -> None:
    """Self-contained walkthrough of all four ContextSlim features.

    Uses a realistic ATO/NIST 800-53 compliance conversation. No API key
    is required for the prune and inject sections. Compression requires
    ANTHROPIC_API_KEY.
    """
    import tempfile

    console.print()
    console.print(Panel(
        "[bold]ContextSlim Demo[/bold]\n"
        "Middleware features for Claude API token reduction\n"
        "[dim]Defense compliance conversation — NIST 800-53 ATO context[/dim]",
        border_style="blue",
    ))

    # ── 1. show original conversation ─────────────────────────────────────────
    messages = _DEMO_CONVO
    original_tokens = count_messages(messages)
    non_system = [m for m in messages if m["role"] != "system"]

    console.print()
    console.print("[bold underline]Feature 1 — Prune stale turns[/bold underline]")
    console.print(f"Conversation: [cyan]{len(non_system)} turns[/cyan]  |  "
                  f"[cyan]{original_tokens:,} tokens[/cyan]")
    console.print()
    console.print("[dim]First 3 turns cover SSP overview, FIPS 199, and RMF steps.[/dim]")
    console.print("[dim]Current task has shifted to AC-2 account management.[/dim]")
    console.print(f"[dim]Similarity reference: \"{_DEMO_QUERY}\"[/dim]")

    cs = ContextSlim(stale_threshold=0.30, keep_recent=3)
    slimmed, stats = cs.process(
        messages,
        query=_DEMO_QUERY,
        prune=True,
        compress=False,
        use_cache=False,
        dry_run=True,
    )

    console.print()
    console.print(f"  Original:   [bold]{stats.original_tokens:>5,}[/bold] tokens")
    console.print(f"  After slim: [bold green]{stats.slimmed_tokens:>5,}[/bold green] tokens  "
                  f"[green]−{stats.tokens_saved:,} ({stats.savings_pct:.1f}%)[/green]")
    console.print(f"  Turns pruned: [cyan]{stats.turns_pruned}[/cyan] "
                  f"(early SSP/FIPS-199/RMF discussion, below similarity threshold)")
    console.print(f"  {_token_bar(stats.original_tokens, stats.slimmed_tokens)}")

    # ── 2. file injection ─────────────────────────────────────────────────────
    console.print()
    console.print("[bold underline]Feature 2 — Relevance-ranked file injection[/bold underline]")
    console.print(f"Query: [dim]\"{_DEMO_QUERY}\"[/dim]")
    console.print("[dim]3 files available: ac2_policy.md, nist_controls.md, README.md[/dim]")
    console.print()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for fname, content in _DEMO_FILES_CONTENT.items():
            (tmp / fname).write_text(content, encoding="utf-8")

        fi = FileInjector(top_k=3)
        all_files = [tmp / fname for fname in _DEMO_FILES_CONTENT]
        results = fi.rank(_DEMO_QUERY, all_files, top_k=3)

        table = Table(show_lines=True)
        table.add_column("Rank", width=5, style="dim")
        table.add_column("Source", style="cyan", width=20)
        table.add_column("Score", width=7)
        table.add_column("Preview")
        for rank, (label, chunk, score) in enumerate(results, 1):
            preview = chunk[:90].replace("\n", " ")
            table.add_row(str(rank), label, f"{score:.3f}", preview)
        console.print(table)

        total_file_tokens = sum(
            estimate_tokens(c) for _, c, _ in fi.rank(_DEMO_QUERY, all_files, top_k=99)
        )
        top3_tokens = sum(estimate_tokens(c) for _, c, _ in results)
        console.print(f"  All chunks: ~{total_file_tokens:,} tokens | "
                      f"Top-3 injected: ~{top3_tokens:,} tokens  "
                      f"[green](−{total_file_tokens - top3_tokens:,})[/green]")

    # ── 3. semantic cache ─────────────────────────────────────────────────────
    console.print()
    console.print("[bold underline]Feature 3 — Semantic similarity cache[/bold underline]")

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        demo_cache_path = Path(f.name)

    try:
        sc = SemanticCache(cache_file=demo_cache_path, hit_threshold=0.92)
        original_prompt = "How do I provide evidence of AC-2 compliance for a cloud system on AWS GovCloud?"
        similar_prompt  = "What evidence is needed to demonstrate AC-2 compliance in AWS GovCloud?"

        demo_response = (
            "For AC-2 in AWS GovCloud: (1) IAM Identity Center provisioning logs, "
            "(2) CloudTrail CreateUser/DeleteUser events, (3) AWS Config iam-no-inline-policy "
            "rule compliance report, (4) quarterly access review exports from IAM Access Analyzer."
        )
        sc.store(original_prompt, demo_response)

        resp1, sim1 = sc.lookup(original_prompt)
        resp2, sim2 = sc.lookup(similar_prompt)
        resp3, sim3 = sc.lookup("What is the capital of France?")

        console.print(f"  Stored: \"{original_prompt[:60]}...\"")
        console.print()

        hit1 = "[bold green]HIT[/bold green]" if resp1 else "[red]MISS[/red]"
        hit2 = "[bold green]HIT[/bold green]" if resp2 else "[red]MISS[/red]"
        hit3 = "[bold green]HIT[/bold green]" if resp3 else "[red]MISS[/red]"

        console.print(f"  Query 1 (exact):   {hit1}  sim={sim1:.3f}  \"{original_prompt[:50]}...\"")
        console.print(f"  Query 2 (similar): {hit2}  sim={sim2:.3f}  \"{similar_prompt[:50]}...\"")
        console.print(f"  Query 3 (unrelated): {hit3}  sim={sim3:.3f}  \"What is the capital of France?\"")
    finally:
        if demo_cache_path.exists():
            demo_cache_path.unlink()

    # ── 4. summary ────────────────────────────────────────────────────────────
    console.print()
    console.print(Panel(
        "[bold]Summary[/bold]\n\n"
        f"  Prune:   {stats.turns_pruned} stale turns removed  "
        f"→ [green]{stats.savings_pct:.1f}% fewer tokens[/green]\n"
        f"  Inject:  sent top-3 of {len(_DEMO_FILES_CONTENT)} files  "
        f"→ [green]{total_file_tokens - top3_tokens:,} file-context tokens saved[/green]\n"
        f"  Cache:   near-identical prompts return cached response  "
        f"→ [green]zero API cost on hits[/green]\n"
        f"  Compress: use --compress flag (requires ANTHROPIC_API_KEY) to further\n"
        f"            compress old history into a factual summary via Claude Haiku",
        border_style="green",
        title="ContextSlim",
    ))


if __name__ == "__main__":
    cli()
