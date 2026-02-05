"""
Knowledge Graph vs Traditional RAG Demo
Groq-based version (NO OpenAI dependency)
"""

import os
import asyncio
from pathlib import Path
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt, Confirm

from traditional_rag import TraditionalRAG
from knowledge_graph import KnowledgeGraphRAG
from comparison import (
    compare_systems,
    run_comparison_suite,
    plot_comparison_metrics,
    visualize_graph
)

console = Console()


# Questions demonstrating KG advantage
DEMO_QUESTIONS = [
    "How does the AuthenticationService relate to the UserManager?",
    "What services depend on the PermissionManager?",
    "Explain the file upload workflow and all services involved.",
    "How are share links related to notifications?",
    "What is the relationship between QuotaManager and StorageManager?",
    "Which services interact with the FileManager?",
    "How does search functionality work with permissions?"
]


# -----------------------------------------------------
# ENVIRONMENT SETUP (GROQ + NEO4J ONLY)
# -----------------------------------------------------

def setup_environment():
    load_dotenv()

    required_vars = [
        "GROQ_API_KEY",
        "NEO4J_URI",
        "NEO4J_USERNAME",
        "NEO4J_PASSWORD"
    ]

    missing = [v for v in required_vars if not os.getenv(v)]

    if missing:
        console.print("[bold red]Missing environment variables:[/bold red]")
        for v in missing:
            console.print(f" - {v}")
        console.print("\nCreate a .env file first.")
        return False

    return True


# -----------------------------------------------------
# SYSTEM INITIALIZATION
# -----------------------------------------------------

async def initialize_systems():

    console.print("\n[bold cyan]Initializing Systems...[/bold cyan]\n")

    neo4j_uri = os.getenv("NEO4J_URI")
    neo4j_user = os.getenv("NEO4J_USERNAME")
    neo4j_password = os.getenv("NEO4J_PASSWORD")

    # ---------- Traditional RAG ----------
    console.print("[yellow]1. Initializing Traditional RAG...[/yellow]")

    rag_system = TraditionalRAG()

    doc_path = Path("sample_data/api_documentation.txt")

    if not doc_path.exists():
        console.print(f"[bold red]Missing sample data: {doc_path}[/bold red]")
        return None, None

    documents = rag_system.load_documents(str(doc_path))
    rag_system.build_index(documents)

    console.print("[green][OK] Traditional RAG ready[/green]\n")

    # ---------- Knowledge Graph RAG ----------
    console.print("[yellow]2. Initializing Knowledge Graph RAG...[/yellow]")

    kg_system = KnowledgeGraphRAG(
        neo4j_uri=neo4j_uri,
        neo4j_user=neo4j_user,
        neo4j_password=neo4j_password
    )

    # Build Neo4j indexes
    await kg_system.graphiti.build_indices_and_constraints()

    stats = kg_system.get_graph_statistics()

    # Rebuild graph option
    if stats["total_nodes"] > 0:
        console.print(f"[yellow]Existing graph: {stats['total_nodes']} nodes[/yellow]")
        if Confirm.ask("Rebuild graph?", default=False):
            kg_system.clear_graph()
            stats = kg_system.get_graph_statistics()

    # Build KG if empty
    if stats["total_nodes"] == 0:
        console.print("[yellow]Building knowledge graph...[/yellow]")

        doc_texts = [doc.page_content for doc in documents]
        await kg_system.add_documents_to_graph(doc_texts)

        stats = kg_system.get_graph_statistics()

        console.print("[green][OK] Knowledge Graph ready[/green]")
        console.print(f"Nodes: {stats['total_nodes']}")
        console.print(f"Relationships: {stats['total_relationships']}")
        console.print(f"Entities: {stats['entities']}")
        console.print(f"Episodes: {stats['episodes']}\n")

    return rag_system, kg_system


# -----------------------------------------------------
# COMPARISON FUNCTIONS
# -----------------------------------------------------

async def run_single_comparison(rag_system, kg_system):

    console.print("\n[bold cyan]Single Question Comparison[/bold cyan]\n")

    for i, q in enumerate(DEMO_QUESTIONS, 1):
        console.print(f"{i}. {q}")

    user_input = Prompt.ask("Enter question number or custom question")

    if user_input.isdigit() and 1 <= int(user_input) <= len(DEMO_QUESTIONS):
        question = DEMO_QUESTIONS[int(user_input) - 1]
    else:
        question = user_input

    await compare_systems(rag_system, kg_system, question, verbose=True)


async def run_full_suite(rag_system, kg_system):

    console.print("\n[bold cyan]Running Comparison Suite[/bold cyan]\n")

    if not Confirm.ask("Run all demo questions?", default=True):
        return

    results = await run_comparison_suite(rag_system, kg_system, DEMO_QUESTIONS)

    plot_comparison_metrics(results, "comparison_metrics.png")
    console.print("[green]Saved metrics plot → comparison_metrics.png[/green]")


def visualize_kg():

    visualize_graph(
        neo4j_uri=os.getenv("NEO4J_URI"),
        neo4j_user=os.getenv("NEO4J_USERNAME"),
        neo4j_password=os.getenv("NEO4J_PASSWORD"),
        output_file="knowledge_graph.html",
        max_nodes=100
    )

    console.print("[green]Graph visualization saved[/green]")


async def interactive_mode(rag_system, kg_system):

    console.print("\nType 'exit' to stop\n")

    while True:
        q = Prompt.ask("Question")

        if q.lower() in ["exit", "quit"]:
            break

        await compare_systems(rag_system, kg_system, q, verbose=True)


# -----------------------------------------------------
# MAIN MENU
# -----------------------------------------------------

async def main():

    console.print(Panel.fit(
        "[bold green]Knowledge Graph vs Traditional RAG Demo[/bold green]",
        border_style="green"
    ))

    if not setup_environment():
        return

    rag_system, kg_system = await initialize_systems()

    if not rag_system:
        return

    while True:

        console.print("\n" + "="*70)
        console.print("1. Single question comparison")
        console.print("2. Full comparison suite")
        console.print("3. Visualize knowledge graph")
        console.print("4. Interactive mode")
        console.print("5. Graph statistics")
        console.print("6. Exit")

        choice = Prompt.ask("Select", choices=["1","2","3","4","5","6"])

        if choice == "1":
            await run_single_comparison(rag_system, kg_system)

        elif choice == "2":
            await run_full_suite(rag_system, kg_system)

        elif choice == "3":
            visualize_kg()

        elif choice == "4":
            await interactive_mode(rag_system, kg_system)

        elif choice == "5":
            stats = kg_system.get_graph_statistics()
            console.print(stats)

        else:
            kg_system.close()
            console.print("Done.")
            break


if __name__ == "__main__":
    asyncio.run(main())
