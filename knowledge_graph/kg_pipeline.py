"""Knowledge Graph RAG Pipeline using Graphiti + Neo4j + Groq LLM."""

import os
import time
from typing import Dict
from datetime import datetime

from graphiti_core import Graphiti
from graphiti_core.nodes import EpisodeType
from neo4j import GraphDatabase
from groq import Groq


class KnowledgeGraphRAG:

    def __init__(
        self,
        neo4j_uri: str,
        neo4j_user: str,
        neo4j_password: str,
        model_name: str = "gpt-4o-mini"
    ):

        self.neo4j_uri = neo4j_uri
        self.neo4j_user = neo4j_user
        self.neo4j_password = neo4j_password
        self.model_name = model_name

        # Neo4j driver
        self.driver = GraphDatabase.driver(
            neo4j_uri,
            auth=(neo4j_user, neo4j_password)
        )

        # Graphiti LLM client (OpenRouter setup)
        from graphiti_core.llm_client import OpenAIClient
        from graphiti_core.llm_client.config import LLMConfig

        llm_config = LLMConfig(
            api_key=os.getenv("OPENROUTER_API_KEY"),
            model="openai/gpt-4o-mini",
            base_url="https://openrouter.ai/api/v1"
        )

        llm_client = OpenAIClient(config=llm_config)

        self.graphiti = Graphiti(
            uri=neo4j_uri,
            user=neo4j_user,
            password=neo4j_password,
            llm_client=llm_client
        )

        # Groq client for answering questions
        self.groq_client = Groq(
            api_key=os.getenv("GROQ_API_KEY")
        )

        print("Knowledge Graph RAG initialized")

    # --------------------------------------------------

    def generate_answer(self, prompt: str) -> str:
        """Generate answer using Groq LLM."""

        response = self.groq_client.chat.completions.create(
            model="llama3-70b-8192",
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )

        return response.choices[0].message.content

    # --------------------------------------------------

    def clear_graph(self):
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
        print("Graph cleared")

    # --------------------------------------------------

    async def add_documents_to_graph(self, documents, source="api_documentation"):

        print(f"Adding {len(documents)} documents to knowledge graph...")
        start_time = time.time()

        for i, doc in enumerate(documents):
            await self.graphiti.add_episode(
                name=f"{source}_chunk_{i}",
                episode_body=doc,
                source_description=f"Document chunk {i}",
                reference_time=datetime.now(),
                source=EpisodeType.text
            )

        print(f"Knowledge graph built in {time.time()-start_time:.2f}s")

    # --------------------------------------------------

    async def query(self, question: str, max_facts: int = 10):

        print(f"\nQuerying Knowledge Graph: {question}")
        start_time = time.time()

        results = await self.graphiti.search(
            query=question,
            num_results=max_facts
        )

        facts = []
        for r in results:
            if hasattr(r, "fact"):
                facts.append(r.fact)
            elif hasattr(r, "content"):
                facts.append(r.content)

        context = "\n\n".join(facts) if facts else "No relevant facts found."

        prompt = f"""
You are an AI assistant.

Use ONLY the knowledge graph facts below.

Facts:
{context}

Question:
{question}

Answer:
"""

        answer = self.generate_answer(prompt)

        total_time = time.time() - start_time

        return {
            "answer": answer,
            "facts": facts,
            "metrics": {
                "query_time": total_time,
                "num_facts": len(facts),
                "retrieval_method": "knowledge_graph"
            }
        }

    # --------------------------------------------------

    def get_graph_statistics(self) -> Dict[str, int]:
        """Get statistics about the knowledge graph."""

        with self.driver.session() as session:
            node_count = session.run(
                "MATCH (n) RETURN count(n) AS count"
            ).single()["count"]

            rel_count = session.run(
                "MATCH ()-[r]->() RETURN count(r) AS count"
            ).single()["count"]

            entity_count = session.run(
                "MATCH (n:Entity) RETURN count(n) AS count"
            ).single()["count"]

            episode_count = session.run(
                "MATCH (n:Episode) RETURN count(n) AS count"
            ).single()["count"]

        return {
            "total_nodes": node_count,
            "total_relationships": rel_count,
            "entities": entity_count,
            "episodes": episode_count,
        }

    # --------------------------------------------------

    def close(self):
        self.driver.close()
        print("Neo4j connection closed")
