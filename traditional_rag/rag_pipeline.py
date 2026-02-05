"""
Traditional RAG Pipeline
Groq LLM + HuggingFace embeddings + FAISS vector store.
"""

import os
import time
from typing import List, Dict, Any

from groq import Groq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document


class TraditionalRAG:
    """Traditional Retrieval-Augmented Generation system."""

    def __init__(
        self,
        model_name: str = "llama3-70b-8192",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ):

        self.model_name = model_name
        self.vectorstore = None

        # Validate Groq API key
        groq_key = os.getenv("GROQ_API_KEY")
        if not groq_key:
            raise ValueError("Missing GROQ_API_KEY in .env file")

        self.groq_client = Groq(api_key=groq_key)

        # Embeddings (local HuggingFace)
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model
        )

        # Text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""]
        )

    # --------------------------------------------------

    def load_documents(self, file_path: str) -> List[Document]:
        """Load and split documents."""
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        chunks = self.text_splitter.split_text(content)

        documents = [
            Document(
                page_content=chunk,
                metadata={"source": file_path, "chunk_id": i}
            )
            for i, chunk in enumerate(chunks)
        ]

        print(f"Loaded {len(documents)} chunks from {file_path}")
        return documents

    # --------------------------------------------------

    def build_index(self, documents: List[Document]) -> None:
        """Build FAISS vector index."""
        print("Building FAISS index...")
        start_time = time.time()

        self.vectorstore = FAISS.from_documents(
            documents=documents,
            embedding=self.embeddings
        )

        print(f"FAISS index built in {time.time() - start_time:.2f}s")

    # --------------------------------------------------

    def generate_answer(self, prompt: str) -> str:
        """Generate answer using Groq LLM."""
        try:
            response = self.groq_client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0
            )

            return response.choices[0].message.content

        except Exception as e:
            return f"LLM Error: {str(e)}"

    # --------------------------------------------------

    def query(self, question: str) -> Dict[str, Any]:
        """Query RAG system."""

        if not self.vectorstore:
            raise ValueError("Index not built. Call build_index() first.")

        print(f"\nQuery: {question}")
        start_time = time.time()

        # Retrieve relevant chunks
        docs = self.vectorstore.similarity_search(question, k=4)
        context = "\n\n".join(doc.page_content for doc in docs)

        prompt = f"""
You are a knowledgeable AI assistant.

Answer ONLY from the provided context.
If the answer is not present, say "Not found in context".

Context:
{context}

Question:
{question}

Answer:
"""

        answer = self.generate_answer(prompt)

        query_time = time.time() - start_time

        return {
            "answer": answer,
            "source_documents": docs,
            "metrics": {
                "query_time": round(query_time, 2),
                "num_source_chunks": len(docs),
                "answer_tokens": len(answer.split()),
                "retrieval_method": "vector_similarity"
            }
        }

    # --------------------------------------------------

    def similarity_search(self, query: str, k: int = 4):
        """Retrieve similar documents only."""
        if not self.vectorstore:
            raise ValueError("Index not built.")

        return self.vectorstore.similarity_search(query, k=k)

    # --------------------------------------------------

    def save_index(self, path: str):
        """Save FAISS index."""
        if self.vectorstore:
            self.vectorstore.save_local(path)
            print(f"Index saved → {path}")

    def load_index(self, path: str):
        """Load FAISS index."""
        self.vectorstore = FAISS.load_local(
            path,
            embeddings=self.embeddings,
            allow_dangerous_deserialization=True
        )
        print(f"Index loaded ← {path}")
