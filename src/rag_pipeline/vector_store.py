import faiss
import numpy as np
import pickle
import logging
from pathlib import Path
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VectorStore:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.dimension = 384
        self.index = faiss.IndexFlatL2(self.dimension)
        self.chunks = []
        self.metadata = []

    def chunk_text(self, text, chunk_size=300, overlap=50):
        words = text.split()
        chunks = []
        i = 0
        while i < len(words):
            chunk = " ".join(words[i:i+chunk_size])
            chunks.append(chunk)
            i += chunk_size - overlap
        return chunks

    def load_document(self, file_path, doc_name=None):
        path = Path(file_path)
        doc_name = doc_name or path.name
        text = path.read_text(encoding="utf-8")
        chunks = self.chunk_text(text)
        logger.info(f"Loaded {doc_name}: {len(chunks)} chunks")
        return chunks, doc_name

    def add_documents(self, file_paths):
        all_chunks = []
        for fp in file_paths:
            chunks, doc_name = self.load_document(fp)
            for i, chunk in enumerate(chunks):
                self.chunks.append(chunk)
                self.metadata.append({
                    "doc_name": doc_name,
                    "chunk_id": i,
                    "source": str(fp)
                })
            all_chunks.extend(chunks)

        logger.info(f"Embedding {len(all_chunks)} chunks...")
        embeddings = self.model.encode(
            all_chunks,
            show_progress_bar=True,
            batch_size=32
        )
        embeddings = np.array(embeddings).astype("float32")
        self.index.add(embeddings)
        logger.info(f"Added {len(all_chunks)} chunks to vector store")
        return len(all_chunks)

    def search(self, query, top_k=5):
        query_embedding = self.model.encode([query]).astype("float32")
        distances, indices = self.index.search(query_embedding, top_k)
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.chunks):
                results.append({
                    "chunk": self.chunks[idx],
                    "metadata": self.metadata[idx],
                    "distance": float(dist),
                    "relevance_score": round(1 / (1 + float(dist)), 4)
                })
        return results

    def save(self, save_dir):
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(save_dir / "faiss.index"))
        with open(save_dir / "chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)
        with open(save_dir / "metadata.pkl", "wb") as f:
            pickle.dump(self.metadata, f)
        logger.info(f"Vector store saved to {save_dir}")

    def load(self, save_dir):
        save_dir = Path(save_dir)
        self.index = faiss.read_index(str(save_dir / "faiss.index"))
        with open(save_dir / "chunks.pkl", "rb") as f:
            self.chunks = pickle.load(f)
        with open(save_dir / "metadata.pkl", "rb") as f:
            self.metadata = pickle.load(f)
        logger.info(f"Loaded vector store: {len(self.chunks)} chunks")

if __name__ == "__main__":
    store = VectorStore()
    docs = list(Path("/home/ssm-user/urban-infra-audit/data/rag_docs").glob("*.txt"))
    print(f"Found {len(docs)} documents")
    total = store.add_documents(docs)
    store.save("/home/ssm-user/urban-infra-audit/data/faiss_index")

    print("\nTesting retrieval:")
    queries = [
        "pothole repair timeline penalty",
        "exposed reinforcement bar treatment",
        "waterlogging foundation risk"
    ]
    for q in queries:
        print(f"\nQuery: {q}")
        results = store.search(q, top_k=2)
        for r in results:
            print(f"  [{r['relevance_score']}] {r['chunk'][:150]}...")
    print("\nVector store ready")
