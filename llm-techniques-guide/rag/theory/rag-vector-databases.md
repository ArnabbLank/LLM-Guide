# RAG & Vector Databases - Theory

## Retrieval-Augmented Generation (RAG) Fundamentals

### Core Concepts

#### What is RAG?
**Definition**: A technique that enhances language models by retrieving relevant information from external knowledge sources during generation.

**Mathematical Framework**:
```
P(y|x) = Σ_z P(y|x,z) × P(z|x)
where:
- x = input query
- y = generated output  
- z = retrieved context
- P(z|x) = retrieval probability
- P(y|x,z) = generation probability given context
```

#### RAG vs Fine-tuning
| Aspect | RAG | Fine-tuning |
|--------|-----|-------------|
| Knowledge Updates | Real-time | Requires retraining |
| Computational Cost | Higher inference | Higher training |
| Factual Accuracy | Higher | Lower |
| Domain Adaptation | Easy | Complex |
| Hallucination | Reduced | Higher risk |

### RAG Architecture Components

#### 1. Document Processing Pipeline
**Chunking Strategies**:
- **Fixed-size chunking**: Equal token/character segments
- **Semantic chunking**: Sentence/paragraph boundaries
- **Hierarchical chunking**: Multi-level document structure
- **Sliding window**: Overlapping segments for context

**Chunk Size Optimization**:
```
Optimal chunk size = f(model_context_window, retrieval_k, query_complexity)

Typical ranges:
- Short queries: 128-256 tokens
- Medium queries: 256-512 tokens  
- Long queries: 512-1024 tokens
```

#### 2. Embedding Models
**Dense Retrieval Models**:
- **Sentence-BERT**: General-purpose embeddings
- **DPR (Dense Passage Retrieval)**: Question-answering optimized
- **E5**: Multilingual and multi-task embeddings
- **BGE**: High-performance Chinese and English

**Embedding Dimensions**:
```
Common dimensions: 384, 768, 1024, 1536
Trade-offs:
- Higher dimensions: Better accuracy, more storage
- Lower dimensions: Faster search, less storage
```

#### 3. Vector Databases

**Core Operations**:
- **Indexing**: Convert documents to searchable vectors
- **Similarity Search**: Find most relevant documents
- **Filtering**: Apply metadata constraints
- **Hybrid Search**: Combine dense and sparse retrieval

**Distance Metrics**:
```
Cosine Similarity: cos(θ) = (A·B)/(||A||×||B||)
Euclidean Distance: d = √(Σ(ai-bi)²)
Dot Product: A·B = Σ(ai×bi)
```

### Vector Database Technologies

#### FAISS (Facebook AI Similarity Search)
**Characteristics**:
- In-memory vector search
- Highly optimized for CPU/GPU
- Multiple index types (Flat, IVF, HNSW)
- No built-in persistence

**Index Types**:
```
IndexFlatL2: Exact search, O(n) complexity
IndexIVFFlat: Inverted file, faster approximate search
IndexHNSW: Hierarchical navigable small world graphs
IndexPQ: Product quantization for memory efficiency
```

#### Pinecone
**Characteristics**:
- Managed cloud service
- Automatic scaling
- Real-time updates
- Built-in metadata filtering

**Performance Characteristics**:
```
Latency: <100ms for most queries
Throughput: 10K+ QPS per pod
Accuracy: >95% recall at top-10
Storage: Unlimited with horizontal scaling
```

#### Weaviate
**Characteristics**:
- Open-source vector database
- GraphQL API
- Built-in ML models
- Hybrid search capabilities

**Unique Features**:
```
- Automatic vectorization
- Multi-modal support (text, images)
- Real-time classification
- Contextual search
```

#### Chroma
**Characteristics**:
- Lightweight, embeddable
- Python-native
- Simple API
- Good for prototyping

#### Qdrant
**Characteristics**:
- Rust-based performance
- Advanced filtering
- Distributed architecture
- Payload-based search

### Advanced RAG Techniques

#### Hierarchical RAG
**Multi-level Retrieval**:
```
Level 1: Document-level retrieval (broad topics)
Level 2: Section-level retrieval (specific areas)
Level 3: Chunk-level retrieval (precise information)
```

**Benefits**:
- Better context understanding
- Reduced noise in retrieval
- Improved answer quality

#### Multi-Query RAG
**Process**:
1. Generate multiple query variations
2. Retrieve for each variation
3. Merge and deduplicate results
4. Rank by relevance scores

**Query Generation Strategies**:
```
- Paraphrasing: Rephrase original query
- Decomposition: Break into sub-questions
- Expansion: Add related terms
- Perspective shift: Different viewpoints
```

#### Self-RAG
**Concept**: Model generates its own retrieval queries and evaluates retrieved content.

**Process**:
```
1. Generate initial response
2. Identify knowledge gaps
3. Formulate retrieval queries
4. Retrieve relevant information
5. Refine response with new context
6. Repeat until satisfied
```

#### Corrective RAG (CRAG)
**Concept**: Evaluate retrieval quality and correct if needed.

**Evaluation Criteria**:
```
- Relevance score threshold
- Factual consistency check
- Coverage assessment
- Confidence estimation
```

### Hybrid Search Strategies

#### Dense + Sparse Retrieval
**Combination Methods**:
```
Linear Combination: score = α×dense_score + β×sparse_score
Rank Fusion: Combine rankings from both methods
Cascade: Use sparse as first-stage filter
```

**Sparse Retrieval Methods**:
- **BM25**: Traditional keyword search
- **TF-IDF**: Term frequency-inverse document frequency
- **SPLADE**: Learned sparse representations

#### Reranking
**Two-stage Retrieval**:
```
Stage 1: Fast retrieval (1000+ candidates)
Stage 2: Precise reranking (top 10-50)
```

**Reranking Models**:
- **Cross-encoders**: Joint query-document encoding
- **ColBERT**: Efficient late interaction
- **MonoT5**: T5-based reranking

### RAG Evaluation Metrics

#### Retrieval Metrics
```
Recall@k = |relevant ∩ retrieved@k| / |relevant|
Precision@k = |relevant ∩ retrieved@k| / k
MRR = 1/n × Σ(1/rank_i)
NDCG@k = DCG@k / IDCG@k
```

#### Generation Metrics
```
Faithfulness: Generated content consistency with retrieved docs
Answer Relevance: Response relevance to query
Context Precision: Precision of retrieved context
Context Recall: Recall of retrieved context
```

#### End-to-End Metrics
```
Exact Match: Exact answer matching
F1 Score: Token-level F1 between generated and reference
BLEU/ROUGE: N-gram overlap metrics
BERTScore: Semantic similarity using BERT
```

### RAG Optimization Strategies

#### Chunk Optimization
**Adaptive Chunking**:
```python
def adaptive_chunk_size(document_type, content_complexity):
    base_size = 512
    
    if document_type == "technical":
        return base_size * 0.8  # Smaller for dense content
    elif document_type == "narrative":
        return base_size * 1.5  # Larger for flowing text
    
    return base_size
```

#### Embedding Fine-tuning
**Domain Adaptation**:
```
1. Collect domain-specific query-document pairs
2. Fine-tune embedding model on domain data
3. Evaluate on domain-specific benchmarks
4. Deploy optimized embeddings
```

#### Query Enhancement
**Techniques**:
```
- Query expansion with synonyms
- Query decomposition for complex questions
- Query reformulation based on retrieval results
- Multi-turn query refinement
```

### Production Considerations

#### Scalability Patterns
**Horizontal Scaling**:
```
- Shard vector index across multiple nodes
- Distribute queries using load balancer
- Replicate for high availability
- Cache frequent queries
```

**Vertical Scaling**:
```
- Optimize index parameters
- Use quantization for memory efficiency
- Implement approximate search
- Batch processing for throughput
```

#### Latency Optimization
**Techniques**:
```
- Pre-compute embeddings for static content
- Use approximate nearest neighbor search
- Implement result caching
- Optimize network topology
```

**Latency Targets**:
```
Real-time applications: <100ms
Interactive applications: <500ms
Batch processing: <5s
```

#### Cost Optimization
**Strategies**:
```
- Right-size vector dimensions
- Use quantization for storage
- Implement tiered storage
- Optimize query patterns
```

### Integration Patterns

#### RAG with LLM APIs
**OpenAI Integration**:
```python
def rag_with_openai(query, retrieved_docs):
    context = "\n".join(retrieved_docs)
    
    messages = [
        {"role": "system", "content": "Answer based on provided context."},
        {"role": "user", "content": f"Context: {context}\n\nQuestion: {query}"}
    ]
    
    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=messages,
        temperature=0.1
    )
    
    return response.choices[0].message.content
```

#### RAG with Local Models
**Hugging Face Integration**:
```python
from transformers import pipeline

def rag_with_local_model(query, retrieved_docs):
    qa_pipeline = pipeline("question-answering")
    
    context = " ".join(retrieved_docs)
    
    result = qa_pipeline(
        question=query,
        context=context
    )
    
    return result["answer"]
```

### Emerging RAG Trends

#### Multimodal RAG
**Capabilities**:
- Text + image retrieval
- Video content search
- Audio transcript integration
- Cross-modal understanding

#### Agentic RAG
**Features**:
- Autonomous query planning
- Multi-step retrieval strategies
- Tool integration for data access
- Self-correction mechanisms

#### Federated RAG
**Architecture**:
- Distributed knowledge sources
- Privacy-preserving retrieval
- Cross-organization search
- Secure multi-party computation

### RAG vs Alternatives

#### RAG vs Long Context Models
| Aspect | RAG | Long Context |
|--------|-----|--------------|
| Context Limit | Unlimited | Fixed window |
| Update Frequency | Real-time | Training dependent |
| Computational Cost | Moderate | High |
| Accuracy | High | Variable |

#### RAG vs Knowledge Graphs
| Aspect | RAG | Knowledge Graphs |
|--------|-----|------------------|
| Structure | Unstructured text | Structured relations |
| Query Complexity | Simple to moderate | Complex reasoning |
| Maintenance | Automated | Manual curation |
| Scalability | High | Moderate |

#### RAG vs Memory Networks
| Aspect | RAG | Memory Networks |
|--------|-----|-----------------|
| Memory Type | External documents | Learned representations |
| Interpretability | High | Low |
| Update Mechanism | Document addition | Gradient updates |
| Deployment | Separate systems | Integrated model |
