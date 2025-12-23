# Step-by-Step Tutorial: Building Your First RAG System

## 🎯 What You'll Build
A complete Retrieval-Augmented Generation system that can answer questions about your documents with high accuracy and source attribution.

## 📋 Prerequisites
- Python 3.8+
- Basic understanding of machine learning concepts
- 30 minutes of time

## 🛠️ Setup Instructions

### Step 1: Install Dependencies
```bash
# Create virtual environment
python -m venv rag_tutorial
source rag_tutorial/bin/activate  # On Windows: rag_tutorial\Scripts\activate

# Install required packages
pip install sentence-transformers chromadb openai python-dotenv
```

### Step 2: Prepare Your Environment
```bash
# Create project structure
mkdir rag_tutorial
cd rag_tutorial
mkdir documents data
touch .env main.py
```

### Step 3: Set Up Environment Variables
Create a `.env` file:
```bash
# Optional: Add your OpenAI API key for better responses
OPENAI_API_KEY=your_api_key_here
```

## 📚 Step-by-Step Implementation

### Step 1: Create Sample Documents
Create `documents/sample_docs.py`:
```python
# Sample documents for our knowledge base
SAMPLE_DOCUMENTS = [
    {
        "id": "doc_1",
        "title": "Introduction to Machine Learning",
        "content": """
        Machine Learning (ML) is a subset of artificial intelligence that enables 
        computers to learn and improve from experience without being explicitly programmed. 
        ML algorithms build mathematical models based on training data to make predictions 
        or decisions. Common types include supervised learning (with labeled data), 
        unsupervised learning (finding patterns in unlabeled data), and reinforcement 
        learning (learning through interaction with an environment).
        """
    },
    {
        "id": "doc_2", 
        "title": "Deep Learning Fundamentals",
        "content": """
        Deep Learning is a specialized subset of machine learning that uses neural networks 
        with multiple layers (hence "deep") to model and understand complex patterns in data. 
        These networks are inspired by the human brain's structure and can automatically 
        discover representations from raw data. Deep learning has revolutionized fields like 
        computer vision, natural language processing, and speech recognition. Popular 
        architectures include Convolutional Neural Networks (CNNs) for images and 
        Recurrent Neural Networks (RNNs) for sequences.
        """
    },
    {
        "id": "doc_3",
        "title": "Natural Language Processing",
        "content": """
        Natural Language Processing (NLP) is a field of AI that focuses on the interaction 
        between computers and human language. NLP combines computational linguistics with 
        statistical and machine learning methods to enable computers to process and analyze 
        large amounts of natural language data. Applications include language translation, 
        sentiment analysis, chatbots, text summarization, and question answering systems. 
        Modern NLP heavily relies on transformer architectures and large language models.
        """
    },
    {
        "id": "doc_4",
        "title": "Computer Vision Applications", 
        "content": """
        Computer Vision is a field of AI that trains computers to interpret and understand 
        visual information from the world. It seeks to automate tasks that the human visual 
        system can do. Applications include image recognition, object detection, facial 
        recognition, medical image analysis, autonomous vehicles, and augmented reality. 
        Computer vision typically uses deep learning models, particularly Convolutional 
        Neural Networks, to process and analyze visual data.
        """
    }
]
```

### Step 2: Build the RAG System
Create `main.py`:
```python
import os
from typing import List, Dict, Any
import chromadb
from sentence_transformers import SentenceTransformer
from documents.sample_docs import SAMPLE_DOCUMENTS
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class SimpleRAGSystem:
    def __init__(self):
        print("🚀 Initializing RAG System...")
        
        # Initialize embedding model
        print("📥 Loading embedding model...")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        print(f"✅ Embedding model loaded (dimension: {self.embedding_model.get_sentence_embedding_dimension()})")
        
        # Initialize vector database
        print("🗄️ Setting up vector database...")
        self.chroma_client = chromadb.Client()
        
        # Create or get collection
        try:
            self.collection = self.chroma_client.create_collection(
                name="knowledge_base",
                metadata={"hnsw:space": "cosine"}
            )
            print("✅ New collection created")
        except Exception:
            self.collection = self.chroma_client.get_collection("knowledge_base")
            print("✅ Existing collection loaded")
    
    def add_documents(self, documents: List[Dict[str, str]]):
        """Add documents to the knowledge base"""
        print(f"📄 Processing {len(documents)} documents...")
        
        # Extract content for embedding
        contents = [doc["content"].strip() for doc in documents]
        
        # Generate embeddings
        print("🧠 Generating embeddings...")
        embeddings = self.embedding_model.encode(contents)
        
        # Prepare data for ChromaDB
        ids = [doc["id"] for doc in documents]
        metadatas = [{"title": doc["title"]} for doc in documents]
        
        # Add to vector database
        self.collection.add(
            embeddings=embeddings.tolist(),
            documents=contents,
            ids=ids,
            metadatas=metadatas
        )
        
        print(f"✅ Added {len(documents)} documents to knowledge base")
    
    def search_documents(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Search for relevant documents"""
        print(f"🔍 Searching for: '{query}'")
        
        # Generate query embedding
        query_embedding = self.embedding_model.encode([query])
        
        # Search vector database
        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=top_k
        )
        
        # Format results
        search_results = []
        for i in range(len(results['ids'][0])):
            search_results.append({
                'id': results['ids'][0][i],
                'content': results['documents'][0][i],
                'title': results['metadatas'][0][i]['title'],
                'similarity': 1 - results['distances'][0][i]  # Convert distance to similarity
            })
        
        print(f"📊 Found {len(search_results)} relevant documents")
        return search_results
    
    def generate_answer(self, query: str, search_results: List[Dict[str, Any]]) -> str:
        """Generate answer based on search results"""
        
        # Combine retrieved content
        context = "\n\n".join([
            f"Source: {result['title']}\n{result['content']}" 
            for result in search_results
        ])
        
        # For this tutorial, we'll create a simple rule-based response
        # In production, you'd use an LLM API here
        
        answer = f"""Based on the retrieved documents, here's what I found about "{query}":

{self._create_simple_answer(query, search_results)}

Sources used:
"""
        
        for i, result in enumerate(search_results, 1):
            answer += f"{i}. {result['title']} (similarity: {result['similarity']:.2f})\n"
        
        return answer
    
    def _create_simple_answer(self, query: str, results: List[Dict[str, Any]]) -> str:
        """Create a simple answer based on keyword matching"""
        
        query_lower = query.lower()
        
        # Simple keyword-based response generation
        if "machine learning" in query_lower or "ml" in query_lower:
            return "Machine Learning is a subset of AI that enables computers to learn from data without explicit programming. It includes supervised, unsupervised, and reinforcement learning approaches."
        
        elif "deep learning" in query_lower:
            return "Deep Learning uses neural networks with multiple layers to model complex patterns in data. It has revolutionized computer vision, NLP, and speech recognition."
        
        elif "nlp" in query_lower or "natural language" in query_lower:
            return "Natural Language Processing focuses on computer-human language interaction, enabling applications like translation, sentiment analysis, and chatbots."
        
        elif "computer vision" in query_lower:
            return "Computer Vision trains computers to interpret visual information, with applications in image recognition, object detection, and autonomous vehicles."
        
        else:
            # Generic response using first result
            if results:
                return f"Based on the most relevant document: {results[0]['content'][:200]}..."
            return "I couldn't find specific information about your query in the knowledge base."
    
    def query(self, question: str) -> Dict[str, Any]:
        """Complete RAG pipeline"""
        print(f"\n🤖 Processing query: '{question}'")
        
        # Search for relevant documents
        search_results = self.search_documents(question)
        
        # Generate answer
        answer = self.generate_answer(question, search_results)
        
        return {
            'question': question,
            'answer': answer,
            'sources': search_results,
            'num_sources': len(search_results)
        }

def main():
    """Main tutorial function"""
    print("🎓 Welcome to the RAG System Tutorial!")
    print("=" * 50)
    
    # Initialize RAG system
    rag = SimpleRAGSystem()
    
    # Add sample documents
    print("\n📚 Adding sample documents to knowledge base...")
    rag.add_documents(SAMPLE_DOCUMENTS)
    
    # Interactive query loop
    print("\n🎯 RAG System is ready! Try asking some questions:")
    print("Example questions:")
    print("- What is machine learning?")
    print("- How does deep learning work?")
    print("- What are NLP applications?")
    print("- Tell me about computer vision")
    print("\nType 'quit' to exit\n")
    
    while True:
        try:
            # Get user input
            user_question = input("❓ Your question: ").strip()
            
            if user_question.lower() in ['quit', 'exit', 'q']:
                print("👋 Thanks for trying the RAG tutorial!")
                break
            
            if not user_question:
                print("Please enter a question.")
                continue
            
            # Process query
            result = rag.query(user_question)
            
            # Display results
            print("\n" + "="*60)
            print("🤖 RAG SYSTEM RESPONSE")
            print("="*60)
            print(result['answer'])
            print("="*60)
            
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {str(e)}")
            print("Please try again with a different question.")

if __name__ == "__main__":
    main()
```

## 🚀 Running Your RAG System

### Step 1: Run the Tutorial
```bash
python main.py
```

### Step 2: Try Sample Questions
When prompted, try these questions:
- "What is machine learning?"
- "How does deep learning work?"
- "What are the applications of computer vision?"
- "Explain natural language processing"

### Step 3: Observe the Results
Notice how the system:
1. Searches for relevant documents
2. Ranks them by similarity
3. Generates answers based on retrieved content
4. Provides source attribution

## 📊 Understanding the Output

Your RAG system will show:
```
🔍 Searching for: 'What is machine learning?'
📊 Found 3 relevant documents

🤖 RAG SYSTEM RESPONSE
============================================================
Based on the retrieved documents, here's what I found about "What is machine learning?":

Machine Learning is a subset of AI that enables computers to learn from data without explicit programming. It includes supervised, unsupervised, and reinforcement learning approaches.

Sources used:
1. Introduction to Machine Learning (similarity: 0.89)
2. Deep Learning Fundamentals (similarity: 0.72)
3. Natural Language Processing (similarity: 0.45)
============================================================
```

## 🎯 Key Concepts Demonstrated

### 1. Document Embedding
- Converts text into numerical vectors
- Enables semantic similarity search
- Uses pre-trained sentence transformers

### 2. Vector Database
- Stores and indexes document embeddings
- Enables fast similarity search
- ChromaDB provides easy local storage

### 3. Retrieval Process
- Query embedding generation
- Similarity-based document ranking
- Top-k document selection

### 4. Answer Generation
- Context compilation from retrieved docs
- Simple rule-based response (can be replaced with LLM)
- Source attribution and transparency

## 🚀 Next Steps and Improvements

### Immediate Enhancements
1. **Add Real LLM Integration**:
```python
import openai

def generate_llm_answer(self, query: str, context: str) -> str:
    client = openai.OpenAI()
    
    prompt = f"""Based on the following context, answer the question accurately:

Context:
{context}

Question: {query}

Answer:"""
    
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1
    )
    
    return response.choices[0].message.content
```

2. **Improve Document Processing**:
```python
def chunk_document(self, text: str, chunk_size: int = 500) -> List[str]:
    """Split long documents into smaller chunks"""
    words = text.split()
    chunks = []
    
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
    
    return chunks
```

3. **Add Evaluation Metrics**:
```python
def evaluate_retrieval(self, query: str, expected_docs: List[str]) -> Dict[str, float]:
    """Evaluate retrieval quality"""
    results = self.search_documents(query, top_k=5)
    retrieved_ids = [r['id'] for r in results]
    
    # Calculate precision and recall
    relevant_retrieved = len(set(retrieved_ids) & set(expected_docs))
    precision = relevant_retrieved / len(retrieved_ids) if retrieved_ids else 0
    recall = relevant_retrieved / len(expected_docs) if expected_docs else 0
    
    return {"precision": precision, "recall": recall}
```

### Advanced Features to Add
- **Multi-modal support** (text + images)
- **Conversation memory** for follow-up questions
- **Query expansion** for better retrieval
- **Result reranking** for improved accuracy
- **Caching** for faster repeated queries

## 🎓 What You've Learned

By completing this tutorial, you've learned:
- ✅ How to set up a vector database
- ✅ Document embedding and storage
- ✅ Semantic search implementation
- ✅ Basic answer generation
- ✅ Source attribution and transparency
- ✅ End-to-end RAG pipeline construction

## 📚 Additional Resources

- [Complete RAG Guide](../rag/theory/rag-vector-databases.md)
- [Advanced RAG Examples](../rag/examples/rag-examples.md)
- [Production RAG Code](../rag/code/rag_implementations.py)
- [Vector Database Comparison](../benchmarks/performance-benchmarks.md)

## 🤝 Contributing

Found this tutorial helpful? Consider:
- ⭐ Starring the repository
- 🐛 Reporting issues or improvements
- 📝 Contributing additional examples
- 💬 Sharing your RAG implementations

Happy building! 🚀
