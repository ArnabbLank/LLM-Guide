"""
RAG & Vector Databases - Code Implementations
"""

import numpy as np
import faiss
import chromadb
import pinecone
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any, Optional, Tuple
import json
import time
import hashlib
from dataclasses import dataclass
from abc import ABC, abstractmethod

# ============================================================================
# 1. Vector Database Abstraction Layer
# ============================================================================

@dataclass
class Document:
    id: str
    content: str
    metadata: Dict[str, Any] = None
    embedding: Optional[np.ndarray] = None

class VectorDatabase(ABC):
    """Abstract base class for vector databases"""
    
    @abstractmethod
    def add_documents(self, documents: List[Document]) -> bool:
        pass
    
    @abstractmethod
    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[Document, float]]:
        pass
    
    @abstractmethod
    def delete_document(self, doc_id: str) -> bool:
        pass

# ============================================================================
# 2. FAISS Implementation
# ============================================================================

class FAISSDatabase(VectorDatabase):
    def __init__(self, dimension: int, index_type: str = "flat"):
        self.dimension = dimension
        self.documents: Dict[str, Document] = {}
        
        # Create FAISS index based on type
        if index_type == "flat":
            self.index = faiss.IndexFlatL2(dimension)
        elif index_type == "ivf":
            quantizer = faiss.IndexFlatL2(dimension)
            self.index = faiss.IndexIVFFlat(quantizer, dimension, 100)
        elif index_type == "hnsw":
            self.index = faiss.IndexHNSWFlat(dimension, 32)
        else:
            raise ValueError(f"Unsupported index type: {index_type}")
        
        self.id_to_index = {}
        self.index_to_id = {}
        self.next_index = 0
    
    def add_documents(self, documents: List[Document]) -> bool:
        try:
            embeddings = []
            
            for doc in documents:
                if doc.embedding is None:
                    raise ValueError(f"Document {doc.id} missing embedding")
                
                # Store document
                self.documents[doc.id] = doc
                
                # Map ID to index
                self.id_to_index[doc.id] = self.next_index
                self.index_to_id[self.next_index] = doc.id
                
                embeddings.append(doc.embedding)
                self.next_index += 1
            
            # Add to FAISS index
            embeddings_array = np.array(embeddings).astype('float32')
            
            # Train index if needed (for IVF)
            if hasattr(self.index, 'is_trained') and not self.index.is_trained:
                self.index.train(embeddings_array)
            
            self.index.add(embeddings_array)
            return True
            
        except Exception as e:
            print(f"Error adding documents: {e}")
            return False
    
    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[Document, float]]:
        try:
            # Ensure query is the right shape and type
            query = query_embedding.reshape(1, -1).astype('float32')
            
            # Search FAISS index
            distances, indices = self.index.search(query, top_k)
            
            results = []
            for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
                if idx == -1:  # FAISS returns -1 for empty results
                    continue
                
                doc_id = self.index_to_id[idx]
                document = self.documents[doc_id]
                
                # Convert L2 distance to similarity score
                similarity = 1 / (1 + distance)
                results.append((document, similarity))
            
            return results
            
        except Exception as e:
            print(f"Error searching: {e}")
            return []
    
    def delete_document(self, doc_id: str) -> bool:
        # FAISS doesn't support deletion, would need to rebuild index
        if doc_id in self.documents:
            del self.documents[doc_id]
            return True
        return False
    
    def save_index(self, filepath: str):
        """Save FAISS index to disk"""
        faiss.write_index(self.index, filepath)
    
    def load_index(self, filepath: str):
        """Load FAISS index from disk"""
        self.index = faiss.read_index(filepath)

# ============================================================================
# 3. Chroma Implementation
# ============================================================================

class ChromaDatabase(VectorDatabase):
    def __init__(self, collection_name: str = "documents", persist_directory: str = None):
        self.client = chromadb.Client()
        if persist_directory:
            self.client = chromadb.PersistentClient(path=persist_directory)
        
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
    
    def add_documents(self, documents: List[Document]) -> bool:
        try:
            ids = [doc.id for doc in documents]
            embeddings = [doc.embedding.tolist() for doc in documents]
            documents_text = [doc.content for doc in documents]
            metadatas = [doc.metadata or {} for doc in documents]
            
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents_text,
                metadatas=metadatas
            )
            return True
            
        except Exception as e:
            print(f"Error adding documents to Chroma: {e}")
            return False
    
    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[Document, float]]:
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=top_k
            )
            
            documents_results = []
            
            if results['ids'] and results['ids'][0]:
                for i, doc_id in enumerate(results['ids'][0]):
                    content = results['documents'][0][i]
                    metadata = results['metadatas'][0][i]
                    distance = results['distances'][0][i]
                    
                    # Convert distance to similarity (Chroma uses cosine distance)
                    similarity = 1 - distance
                    
                    doc = Document(
                        id=doc_id,
                        content=content,
                        metadata=metadata
                    )
                    
                    documents_results.append((doc, similarity))
            
            return documents_results
            
        except Exception as e:
            print(f"Error searching Chroma: {e}")
            return []
    
    def delete_document(self, doc_id: str) -> bool:
        try:
            self.collection.delete(ids=[doc_id])
            return True
        except Exception as e:
            print(f"Error deleting document: {e}")
            return False

# ============================================================================
# 4. Pinecone Implementation
# ============================================================================

class PineconeDatabase(VectorDatabase):
    def __init__(self, api_key: str, environment: str, index_name: str, dimension: int):
        pinecone.init(api_key=api_key, environment=environment)
        
        # Create index if it doesn't exist
        if index_name not in pinecone.list_indexes():
            pinecone.create_index(
                name=index_name,
                dimension=dimension,
                metric="cosine"
            )
        
        self.index = pinecone.Index(index_name)
    
    def add_documents(self, documents: List[Document]) -> bool:
        try:
            vectors = []
            
            for doc in documents:
                vector_data = {
                    "id": doc.id,
                    "values": doc.embedding.tolist(),
                    "metadata": {
                        "content": doc.content,
                        **(doc.metadata or {})
                    }
                }
                vectors.append(vector_data)
            
            # Upsert in batches of 100
            batch_size = 100
            for i in range(0, len(vectors), batch_size):
                batch = vectors[i:i + batch_size]
                self.index.upsert(vectors=batch)
            
            return True
            
        except Exception as e:
            print(f"Error adding documents to Pinecone: {e}")
            return False
    
    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[Document, float]]:
        try:
            response = self.index.query(
                vector=query_embedding.tolist(),
                top_k=top_k,
                include_metadata=True
            )
            
            results = []
            
            for match in response['matches']:
                doc = Document(
                    id=match['id'],
                    content=match['metadata']['content'],
                    metadata={k: v for k, v in match['metadata'].items() if k != 'content'}
                )
                
                similarity = match['score']
                results.append((doc, similarity))
            
            return results
            
        except Exception as e:
            print(f"Error searching Pinecone: {e}")
            return []
    
    def delete_document(self, doc_id: str) -> bool:
        try:
            self.index.delete(ids=[doc_id])
            return True
        except Exception as e:
            print(f"Error deleting document: {e}")
            return False

# ============================================================================
# 5. RAG System Implementation
# ============================================================================

class RAGSystem:
    def __init__(self, vector_db: VectorDatabase, embedding_model: str = "all-MiniLM-L6-v2"):
        self.vector_db = vector_db
        self.embedding_model = SentenceTransformer(embedding_model)
        self.chunk_size = 512
        self.chunk_overlap = 50
    
    def add_documents(self, texts: List[str], metadatas: List[Dict] = None) -> bool:
        """Add documents to the RAG system"""
        
        documents = []
        
        for i, text in enumerate(texts):
            # Chunk the document
            chunks = self._chunk_text(text)
            
            for j, chunk in enumerate(chunks):
                # Generate embedding
                embedding = self.embedding_model.encode(chunk)
                
                # Create document
                doc_id = f"doc_{i}_chunk_{j}"
                metadata = metadatas[i] if metadatas else {}
                metadata.update({"chunk_index": j, "source_doc": i})
                
                doc = Document(
                    id=doc_id,
                    content=chunk,
                    metadata=metadata,
                    embedding=embedding
                )
                
                documents.append(doc)
        
        return self.vector_db.add_documents(documents)
    
    def query(self, question: str, top_k: int = 5) -> Dict[str, Any]:
        """Query the RAG system"""
        
        # Generate query embedding
        query_embedding = self.embedding_model.encode(question)
        
        # Search for relevant documents
        results = self.vector_db.search(query_embedding, top_k)
        
        # Format results
        contexts = []
        sources = []
        
        for doc, similarity in results:
            contexts.append(doc.content)
            sources.append({
                "id": doc.id,
                "similarity": similarity,
                "metadata": doc.metadata
            })
        
        return {
            "question": question,
            "contexts": contexts,
            "sources": sources,
            "context_text": "\n\n".join(contexts)
        }
    
    def _chunk_text(self, text: str) -> List[str]:
        """Chunk text into smaller pieces"""
        
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), self.chunk_size - self.chunk_overlap):
            chunk_words = words[i:i + self.chunk_size]
            chunk = " ".join(chunk_words)
            chunks.append(chunk)
            
            if i + self.chunk_size >= len(words):
                break
        
        return chunks

# ============================================================================
# 6. Advanced RAG Techniques
# ============================================================================

class HierarchicalRAG(RAGSystem):
    """Hierarchical RAG with multi-level retrieval"""
    
    def __init__(self, vector_db: VectorDatabase, embedding_model: str = "all-MiniLM-L6-v2"):
        super().__init__(vector_db, embedding_model)
        self.summary_db = ChromaDatabase("summaries")
    
    def add_documents_hierarchical(self, texts: List[str], metadatas: List[Dict] = None):
        """Add documents with hierarchical structure"""
        
        # Add regular chunks
        self.add_documents(texts, metadatas)
        
        # Create and add summaries
        summaries = []
        summary_metadatas = []
        
        for i, text in enumerate(texts):
            # Generate summary (simplified - in practice use summarization model)
            summary = text[:200] + "..." if len(text) > 200 else text
            summaries.append(summary)
            
            metadata = metadatas[i] if metadatas else {}
            metadata.update({"type": "summary", "source_doc": i})
            summary_metadatas.append(metadata)
        
        # Add summaries to separate collection
        summary_docs = []
        for i, summary in enumerate(summaries):
            embedding = self.embedding_model.encode(summary)
            doc = Document(
                id=f"summary_{i}",
                content=summary,
                metadata=summary_metadatas[i],
                embedding=embedding
            )
            summary_docs.append(doc)
        
        self.summary_db.add_documents(summary_docs)
    
    def query_hierarchical(self, question: str, top_k: int = 5) -> Dict[str, Any]:
        """Hierarchical query: summaries first, then detailed chunks"""
        
        # Step 1: Search summaries
        query_embedding = self.embedding_model.encode(question)
        summary_results = self.summary_db.search(query_embedding, top_k=3)
        
        # Step 2: Search detailed chunks from relevant documents
        relevant_docs = [doc.metadata["source_doc"] for doc, _ in summary_results]
        
        # Filter chunks from relevant documents
        detailed_results = self.vector_db.search(query_embedding, top_k=top_k * 2)
        filtered_results = [
            (doc, score) for doc, score in detailed_results
            if doc.metadata.get("source_doc") in relevant_docs
        ][:top_k]
        
        # Format results
        contexts = [doc.content for doc, _ in filtered_results]
        sources = [
            {
                "id": doc.id,
                "similarity": score,
                "metadata": doc.metadata
            }
            for doc, score in filtered_results
        ]
        
        return {
            "question": question,
            "contexts": contexts,
            "sources": sources,
            "context_text": "\n\n".join(contexts),
            "summary_results": len(summary_results),
            "detailed_results": len(filtered_results)
        }

class MultiQueryRAG(RAGSystem):
    """RAG with multiple query variations"""
    
    def generate_query_variations(self, question: str) -> List[str]:
        """Generate variations of the query (simplified implementation)"""
        
        variations = [
            question,
            f"What is {question}?",
            f"Explain {question}",
            f"How does {question} work?",
            question.replace("?", "").replace("what", "").replace("how", "").strip()
        ]
        
        return list(set(variations))  # Remove duplicates
    
    def query_multi(self, question: str, top_k: int = 5) -> Dict[str, Any]:
        """Query with multiple variations and merge results"""
        
        variations = self.generate_query_variations(question)
        all_results = []
        
        for variation in variations:
            query_embedding = self.embedding_model.encode(variation)
            results = self.vector_db.search(query_embedding, top_k)
            all_results.extend(results)
        
        # Deduplicate and merge scores
        doc_scores = {}
        for doc, score in all_results:
            if doc.id in doc_scores:
                doc_scores[doc.id] = (doc_scores[doc.id][0], max(doc_scores[doc.id][1], score))
            else:
                doc_scores[doc.id] = (doc, score)
        
        # Sort by score and take top_k
        sorted_results = sorted(doc_scores.values(), key=lambda x: x[1], reverse=True)[:top_k]
        
        contexts = [doc.content for doc, _ in sorted_results]
        sources = [
            {
                "id": doc.id,
                "similarity": score,
                "metadata": doc.metadata
            }
            for doc, score in sorted_results
        ]
        
        return {
            "question": question,
            "query_variations": variations,
            "contexts": contexts,
            "sources": sources,
            "context_text": "\n\n".join(contexts)
        }

# ============================================================================
# 7. RAG Evaluation Framework
# ============================================================================

class RAGEvaluator:
    def __init__(self, rag_system: RAGSystem):
        self.rag_system = rag_system
    
    def evaluate_retrieval(self, test_cases: List[Dict]) -> Dict[str, float]:
        """Evaluate retrieval quality"""
        
        total_cases = len(test_cases)
        recall_scores = []
        precision_scores = []
        
        for case in test_cases:
            question = case["question"]
            relevant_doc_ids = set(case["relevant_docs"])
            
            # Get retrieval results
            results = self.rag_system.query(question, top_k=10)
            retrieved_doc_ids = set([source["id"] for source in results["sources"]])
            
            # Calculate metrics
            if relevant_doc_ids:
                recall = len(relevant_doc_ids.intersection(retrieved_doc_ids)) / len(relevant_doc_ids)
                recall_scores.append(recall)
            
            if retrieved_doc_ids:
                precision = len(relevant_doc_ids.intersection(retrieved_doc_ids)) / len(retrieved_doc_ids)
                precision_scores.append(precision)
        
        return {
            "recall": np.mean(recall_scores) if recall_scores else 0,
            "precision": np.mean(precision_scores) if precision_scores else 0,
            "f1": 2 * np.mean(recall_scores) * np.mean(precision_scores) / (np.mean(recall_scores) + np.mean(precision_scores)) if recall_scores and precision_scores else 0
        }
    
    def evaluate_answer_quality(self, test_cases: List[Dict]) -> Dict[str, float]:
        """Evaluate generated answer quality (requires LLM integration)"""
        
        # This would integrate with an LLM to generate answers
        # and evaluate them against ground truth
        
        faithfulness_scores = []
        relevance_scores = []
        
        for case in test_cases:
            # Simplified evaluation - in practice would use LLM
            faithfulness_scores.append(0.85)  # Mock score
            relevance_scores.append(0.82)     # Mock score
        
        return {
            "faithfulness": np.mean(faithfulness_scores),
            "relevance": np.mean(relevance_scores)
        }

# ============================================================================
# 8. Production RAG System
# ============================================================================

class ProductionRAGSystem:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
        # Initialize components based on config
        if config["vector_db"]["type"] == "faiss":
            self.vector_db = FAISSDatabase(
                dimension=config["embedding"]["dimension"],
                index_type=config["vector_db"]["index_type"]
            )
        elif config["vector_db"]["type"] == "chroma":
            self.vector_db = ChromaDatabase(
                collection_name=config["vector_db"]["collection_name"],
                persist_directory=config["vector_db"]["persist_directory"]
            )
        elif config["vector_db"]["type"] == "pinecone":
            self.vector_db = PineconeDatabase(
                api_key=config["vector_db"]["api_key"],
                environment=config["vector_db"]["environment"],
                index_name=config["vector_db"]["index_name"],
                dimension=config["embedding"]["dimension"]
            )
        
        # Initialize RAG system
        if config["rag"]["type"] == "hierarchical":
            self.rag = HierarchicalRAG(self.vector_db, config["embedding"]["model"])
        elif config["rag"]["type"] == "multi_query":
            self.rag = MultiQueryRAG(self.vector_db, config["embedding"]["model"])
        else:
            self.rag = RAGSystem(self.vector_db, config["embedding"]["model"])
        
        # Initialize evaluator
        self.evaluator = RAGEvaluator(self.rag)
    
    def ingest_documents(self, documents: List[str], metadatas: List[Dict] = None) -> bool:
        """Ingest documents into the system"""
        
        if hasattr(self.rag, 'add_documents_hierarchical'):
            return self.rag.add_documents_hierarchical(documents, metadatas)
        else:
            return self.rag.add_documents(documents, metadatas)
    
    def query(self, question: str, **kwargs) -> Dict[str, Any]:
        """Query the RAG system"""
        
        if hasattr(self.rag, 'query_hierarchical'):
            return self.rag.query_hierarchical(question, **kwargs)
        elif hasattr(self.rag, 'query_multi'):
            return self.rag.query_multi(question, **kwargs)
        else:
            return self.rag.query(question, **kwargs)
    
    def evaluate(self, test_cases: List[Dict]) -> Dict[str, Any]:
        """Evaluate system performance"""
        
        retrieval_metrics = self.evaluator.evaluate_retrieval(test_cases)
        answer_metrics = self.evaluator.evaluate_answer_quality(test_cases)
        
        return {
            "retrieval": retrieval_metrics,
            "answer_quality": answer_metrics,
            "overall_score": (retrieval_metrics["f1"] + answer_metrics["faithfulness"]) / 2
        }

# ============================================================================
# 9. Example Usage
# ============================================================================

def main():
    """Example usage of RAG system"""
    
    # Configuration
    config = {
        "vector_db": {
            "type": "chroma",
            "collection_name": "test_docs",
            "persist_directory": "./chroma_db"
        },
        "embedding": {
            "model": "all-MiniLM-L6-v2",
            "dimension": 384
        },
        "rag": {
            "type": "basic"
        }
    }
    
    # Initialize system
    rag_system = ProductionRAGSystem(config)
    
    # Sample documents
    documents = [
        "Artificial intelligence is transforming healthcare by enabling faster diagnosis and personalized treatment plans.",
        "Machine learning algorithms can analyze medical images to detect diseases like cancer with high accuracy.",
        "Natural language processing helps doctors extract insights from patient records and medical literature."
    ]
    
    metadatas = [
        {"source": "healthcare_ai.pdf", "page": 1},
        {"source": "medical_ml.pdf", "page": 3},
        {"source": "nlp_medicine.pdf", "page": 2}
    ]
    
    # Ingest documents
    print("Ingesting documents...")
    success = rag_system.ingest_documents(documents, metadatas)
    print(f"Ingestion successful: {success}")
    
    # Query the system
    print("\nQuerying the system...")
    question = "How is AI used in healthcare?"
    results = rag_system.query(question, top_k=3)
    
    print(f"Question: {results['question']}")
    print(f"Number of contexts: {len(results['contexts'])}")
    print(f"Context: {results['context_text'][:200]}...")
    
    # Evaluate (with mock test cases)
    test_cases = [
        {
            "question": "How is AI used in healthcare?",
            "relevant_docs": ["doc_0_chunk_0", "doc_1_chunk_0"],
            "expected_answer": "AI is used in healthcare for diagnosis and treatment"
        }
    ]
    
    print("\nEvaluating system...")
    evaluation = rag_system.evaluate(test_cases)
    print(f"Evaluation results: {evaluation}")

if __name__ == "__main__":
    main()
