# RAG & Vector Database Examples

## Example 1: Building a Production RAG System

### Scenario: Customer Support Knowledge Base

**Requirements**:
- 50K+ support documents
- <2 second response time
- 95%+ answer accuracy
- Multi-language support

**Architecture Design**:
```
Documents → Chunking → Embedding → Vector DB → Retrieval → LLM → Response
     ↓         ↓          ↓          ↓          ↓        ↓        ↓
   PDF/HTML  512 tokens  E5-large  Pinecone   Top-5   GPT-4   Filtered
```

**Implementation Results**:

**Document Processing Pipeline**:
```python
# Processing 50,000 documents
Total documents: 50,247
Average document length: 2,340 tokens
Chunks created: 187,432
Average chunk size: 487 tokens
Processing time: 3.2 hours
```

**Embedding Performance**:
```python
Model: intfloat/e5-large-v2
Embedding dimension: 1024
Processing speed: 1,200 docs/minute
Total embeddings: 187,432
Storage size: 765 MB
```

**Vector Database Setup (Pinecone)**:
```python
Index configuration:
- Metric: cosine similarity
- Pods: 2x p1.x1 (for redundancy)
- Replicas: 2
- Shards: 1
- Total capacity: 1M vectors
```

**Retrieval Performance**:
| Metric | Target | Achieved |
|--------|--------|----------|
| Query Latency | <500ms | 340ms |
| Recall@5 | >90% | 94.2% |
| Precision@5 | >80% | 87.6% |
| Throughput | 100 QPS | 150 QPS |

**End-to-End Results**:
```
Total Response Time: 1.7s (avg)
- Retrieval: 340ms
- LLM Generation: 1,200ms  
- Post-processing: 160ms

Answer Quality:
- Factual Accuracy: 96.3%
- Relevance Score: 4.2/5
- User Satisfaction: 4.4/5
- Hallucination Rate: 2.1%
```

## Example 2: Multi-Modal RAG Implementation

### Scenario: Technical Documentation with Diagrams

**Challenge**: Answer questions about technical manuals containing text, images, and diagrams.

**Multi-Modal Architecture**:
```
Text Pipeline:
Documents → Text Extraction → Chunking → Text Embeddings → Vector DB

Image Pipeline:  
Documents → Image Extraction → Image Embeddings → Vector DB

Fusion Pipeline:
Query → Multi-Modal Retrieval → Context Fusion → Generation
```

**Implementation Details**:

**Text Processing**:
```python
Text Extractor: PyPDF2 + OCR fallback
Chunk Strategy: Semantic chunking (sentence boundaries)
Text Embeddings: sentence-transformers/all-MiniLM-L6-v2
Vector DB: Weaviate (multi-modal support)
```

**Image Processing**:
```python
Image Extractor: pdf2image + PIL
Image Embeddings: OpenAI CLIP (ViT-B/32)
Image Preprocessing: Resize to 224x224, normalize
Storage: Base64 encoded in metadata
```

**Performance Comparison**:
| Query Type | Text-Only RAG | Multi-Modal RAG | Improvement |
|------------|---------------|-----------------|-------------|
| Text Questions | 87% accuracy | 89% accuracy | +2% |
| Diagram Questions | 34% accuracy | 78% accuracy | +129% |
| Mixed Questions | 61% accuracy | 84% accuracy | +38% |
| Overall | 72% accuracy | 85% accuracy | +18% |

**Resource Usage**:
```
Storage Requirements:
- Text embeddings: 245 MB
- Image embeddings: 1.2 GB
- Original images: 3.8 GB
- Total: 5.2 GB

Processing Time:
- Text processing: 45 minutes
- Image processing: 2.3 hours
- Total setup time: 2.75 hours
```

## Example 3: Hierarchical RAG for Long Documents

### Scenario: Legal Document Analysis

**Challenge**: Process 500+ page legal documents with complex hierarchical structure.

**Hierarchical Strategy**:
```
Level 1: Document Summary (1 chunk per document)
Level 2: Section Summaries (1 chunk per major section)  
Level 3: Paragraph Chunks (detailed content)
Level 4: Sentence Fragments (specific facts)
```

**Implementation Architecture**:
```python
Document Structure:
├── Document Summary (embedding)
├── Chapter 1 Summary (embedding)
│   ├── Section 1.1 Chunks (embeddings)
│   └── Section 1.2 Chunks (embeddings)
├── Chapter 2 Summary (embedding)
│   ├── Section 2.1 Chunks (embeddings)
│   └── Section 2.2 Chunks (embeddings)
```

**Retrieval Strategy**:
```python
def hierarchical_retrieval(query, top_k=5):
    # Level 1: Find relevant documents
    doc_scores = search_document_summaries(query, top_k=3)
    
    # Level 2: Find relevant sections within documents
    section_scores = []
    for doc_id, score in doc_scores:
        sections = search_section_summaries(query, doc_id, top_k=2)
        section_scores.extend(sections)
    
    # Level 3: Find specific chunks within sections
    chunk_scores = []
    for section_id, score in section_scores:
        chunks = search_chunks(query, section_id, top_k=3)
        chunk_scores.extend(chunks)
    
    return chunk_scores[:top_k]
```

**Performance Results**:
| Approach | Precision@5 | Recall@5 | Response Time | Context Quality |
|----------|-------------|----------|---------------|-----------------|
| Flat RAG | 67% | 71% | 1.2s | 6.8/10 |
| Hierarchical RAG | 84% | 89% | 1.8s | 8.4/10 |

**Legal Query Examples**:
```
Query: "What are the penalties for contract breach?"

Flat RAG Result:
- Found scattered references across multiple documents
- Mixed relevant and irrelevant context
- Incomplete penalty information

Hierarchical RAG Result:
- Identified relevant contract law sections
- Retrieved comprehensive penalty frameworks
- Provided structured, complete answer
```

## Example 4: Real-Time RAG with Streaming Updates

### Scenario: News Analysis System

**Requirements**:
- Process 10K+ news articles daily
- Real-time updates to knowledge base
- Sub-second query response
- Temporal relevance weighting

**Streaming Architecture**:
```
News Feed → Real-time Processing → Incremental Indexing → Live Queries
    ↓              ↓                      ↓                 ↓
RSS/API    Embedding Pipeline      Vector DB Updates    User Queries
```

**Implementation Details**:

**Real-time Processing Pipeline**:
```python
Processing Stats (24 hours):
- Articles processed: 12,847
- Average processing time: 2.3s per article
- Embedding generation: 1.1s per article
- Index update: 0.8s per article
- Queue backlog: <50 articles (avg)
```

**Temporal Weighting Strategy**:
```python
def temporal_weight(article_timestamp, current_time, half_life_days=7):
    """Apply exponential decay to older articles"""
    age_days = (current_time - article_timestamp).days
    decay_factor = 0.5 ** (age_days / half_life_days)
    return decay_factor

# Adjust similarity scores by temporal relevance
final_score = similarity_score * temporal_weight(timestamp, now)
```

**Performance Metrics**:
```
Real-time Updates:
- Average ingestion latency: 2.3s
- Index update frequency: Every 30s
- Query freshness: <1 minute lag
- System uptime: 99.7%

Query Performance:
- Average response time: 680ms
- Temporal relevance accuracy: 91%
- Breaking news detection: <5 minutes
- User satisfaction: 4.6/5
```

**Temporal Query Examples**:
```
Query: "Latest developments in AI regulation"

Results with temporal weighting:
1. "EU AI Act passes final vote" (2 hours ago) - Score: 0.94
2. "US Senate hearing on AI safety" (1 day ago) - Score: 0.87  
3. "China announces AI guidelines" (3 days ago) - Score: 0.76

Results without temporal weighting:
1. "History of AI regulation" (6 months ago) - Score: 0.91
2. "EU AI Act passes final vote" (2 hours ago) - Score: 0.89
3. "Academic paper on AI governance" (1 year ago) - Score: 0.85
```

## Example 5: Cost-Optimized RAG Architecture

### Scenario: Startup with Limited Budget

**Constraints**:
- Budget: $200/month
- 1K daily queries
- Acceptable accuracy: >85%
- Response time: <3 seconds

**Cost-Optimized Design**:
```
Local Embeddings + Open Source Vector DB + Smaller LLM
     ↓                    ↓                    ↓
sentence-transformers   Chroma DB         Llama-2-7B
```

**Architecture Decisions**:

**Embedding Model**: 
```python
Model: sentence-transformers/all-MiniLM-L6-v2
- Dimension: 384 (vs 1024 for premium models)
- Speed: 2x faster inference
- Accuracy: 92% of premium model performance
- Cost: Free (self-hosted)
```

**Vector Database**:
```python
Database: Chroma (self-hosted)
- Setup: Single Docker container
- Storage: Local SSD (500GB)
- Backup: Daily to S3 ($5/month)
- Maintenance: Automated scripts
```

**Language Model**:
```python
Model: Llama-2-7B-Chat (quantized)
- Hosting: Single GPU instance (g4dn.xlarge)
- Cost: $120/month (spot instance)
- Optimization: INT8 quantization
- Throughput: 15 tokens/second
```

**Cost Breakdown**:
| Component | Monthly Cost | Percentage |
|-----------|--------------|------------|
| GPU Instance (Spot) | $120 | 60% |
| Storage (SSD + S3) | $25 | 12.5% |
| Bandwidth | $15 | 7.5% |
| Monitoring | $10 | 5% |
| Backup/Security | $15 | 7.5% |
| **Total** | **$185** | **92.5%** |

**Performance vs Premium**:
| Metric | Premium RAG | Cost-Optimized | Difference |
|--------|-------------|----------------|------------|
| Accuracy | 94% | 87% | -7% |
| Response Time | 1.2s | 2.4s | +100% |
| Monthly Cost | $800 | $185 | -77% |
| Uptime | 99.9% | 99.2% | -0.7% |

## Example 6: Domain-Specific RAG Fine-tuning

### Scenario: Medical Literature RAG System

**Challenge**: Improve retrieval accuracy for medical queries with domain-specific terminology.

**Fine-tuning Strategy**:
```
Base Model → Domain Data → Fine-tuned Embeddings → Specialized RAG
     ↓            ↓              ↓                    ↓
E5-base    Medical Papers   BioBERT-style        Medical RAG
```

**Training Data Preparation**:
```python
Dataset Composition:
- PubMed abstracts: 2.1M papers
- Medical Q&A pairs: 150K samples  
- Clinical notes (anonymized): 50K documents
- Medical terminology: 500K term definitions

Training Strategy:
- Contrastive learning on medical Q&A pairs
- Hard negative mining from similar papers
- Domain-specific vocabulary expansion
- Multi-task training (retrieval + classification)
```

**Fine-tuning Results**:
| Evaluation Set | Base Model | Fine-tuned | Improvement |
|----------------|------------|------------|-------------|
| Medical Q&A | 72% | 89% | +24% |
| Clinical Queries | 68% | 91% | +34% |
| Drug Information | 75% | 93% | +24% |
| Diagnostic Queries | 71% | 88% | +24% |

**Domain-Specific Examples**:
```
Query: "ACE inhibitor contraindications in CKD patients"

Base Model Retrieval:
- Generic ACE inhibitor information
- General kidney disease overview  
- Mixed relevance results

Fine-tuned Model Retrieval:
- Specific CKD contraindication guidelines
- Dosing adjustments for renal impairment
- Clinical study results on ACE inhibitors in CKD
- Drug interaction warnings
```

**Medical Terminology Handling**:
```python
# Improved handling of medical abbreviations
Query: "MI risk factors"
Base Model: Confused "MI" with multiple meanings
Fine-tuned: Correctly identifies "Myocardial Infarction"

Query: "COPD exacerbation treatment"  
Base Model: Generic respiratory information
Fine-tuned: Specific COPD management protocols
```

## Example 7: Multilingual RAG Implementation

### Scenario: Global Customer Support (5 Languages)

**Requirements**:
- Support English, Spanish, French, German, Chinese
- Cross-language retrieval capability
- Maintain accuracy across languages
- Single knowledge base

**Multilingual Architecture**:
```
Multilingual Documents → Language Detection → Unified Embedding → Cross-lingual Retrieval
        ↓                      ↓                    ↓                    ↓
   5 Languages            FastText Detector    Multilingual-E5      Language-Agnostic
```

**Implementation Strategy**:

**Embedding Model**:
```python
Model: intfloat/multilingual-e5-large
Languages: 100+ supported
Dimension: 1024
Cross-lingual capability: Query in one language, retrieve in any language
```

**Language Distribution**:
```python
Knowledge Base Composition:
- English: 45% (22,500 docs)
- Spanish: 20% (10,000 docs)  
- French: 15% (7,500 docs)
- German: 12% (6,000 docs)
- Chinese: 8% (4,000 docs)
Total: 50,000 documents
```

**Cross-lingual Performance**:
| Query Language | Retrieved Language | Accuracy | Response Time |
|----------------|-------------------|----------|---------------|
| English | English | 94% | 1.2s |
| English | Spanish | 89% | 1.4s |
| Spanish | English | 87% | 1.5s |
| Chinese | English | 82% | 1.8s |
| German | French | 79% | 1.6s |

**Multilingual Query Examples**:
```
Query (English): "How to reset password?"
Retrieved (Spanish): "Cómo restablecer la contraseña"
Generated Response (English): "To reset your password, follow these steps..."

Query (Chinese): "退款政策是什么？"
Retrieved (English): "Refund policy documentation"  
Generated Response (Chinese): "我们的退款政策如下..."
```

**Language-Specific Optimizations**:
```python
# Chinese text segmentation
def preprocess_chinese(text):
    import jieba
    return " ".join(jieba.cut(text))

# German compound word handling  
def preprocess_german(text):
    # Split compound words for better matching
    return compound_splitter.split(text)

# Spanish accent normalization
def preprocess_spanish(text):
    import unicodedata
    return unicodedata.normalize('NFD', text)
```

## Example 8: RAG with Feedback Loop Optimization

### Scenario: Continuous Improvement through User Feedback

**Feedback Collection Strategy**:
```
User Query → RAG Response → User Feedback → Model Improvement
     ↓            ↓             ↓              ↓
  "Question"   "Answer"    👍/👎/Edit      Retraining Data
```

**Implementation Framework**:

**Feedback Collection**:
```python
Feedback Types:
- Binary rating: Thumbs up/down (85% participation)
- Relevance score: 1-5 scale (45% participation)  
- Correction edits: User-provided corrections (12% participation)
- Implicit feedback: Click-through rates, dwell time

Collection Volume (monthly):
- Total interactions: 50,000
- Explicit feedback: 25,000 ratings
- Detailed feedback: 6,000 corrections
- Implicit signals: 50,000 interactions
```

**Feedback-Driven Improvements**:

**Query Expansion**:
```python
# Learn from successful queries
def expand_query_from_feedback(query, positive_results):
    successful_terms = extract_terms(positive_results)
    expanded_query = query + " " + " ".join(successful_terms[:3])
    return expanded_query

# Example improvement
Original Query: "API rate limits"
User clicked on: "REST API throttling documentation"
Learned expansion: "API rate limits throttling REST"
```

**Retrieval Reranking**:
```python
# Train reranker on user preferences
def train_reranker(feedback_data):
    features = extract_features(query, documents, initial_scores)
    labels = feedback_data['user_ratings']
    
    reranker = LightGBM()
    reranker.fit(features, labels)
    return reranker

# Reranking improvement
Before reranking: 78% user satisfaction
After reranking: 86% user satisfaction (+10%)
```

**Continuous Learning Results**:
| Month | User Satisfaction | Answer Accuracy | Avg Response Time |
|-------|------------------|-----------------|-------------------|
| Month 1 | 72% | 84% | 2.1s |
| Month 3 | 79% | 88% | 1.9s |
| Month 6 | 85% | 92% | 1.7s |
| Month 12 | 89% | 95% | 1.5s |

**A/B Testing Framework**:
```python
# Test different RAG configurations
Experiment Groups:
- Control: Original RAG system (50% traffic)
- Treatment A: Improved chunking (25% traffic)  
- Treatment B: Better reranking (25% traffic)

Results after 2 weeks:
- Control: 82% satisfaction
- Treatment A: 85% satisfaction (+3.7%)
- Treatment B: 87% satisfaction (+6.1%)

Decision: Deploy Treatment B to 100% traffic
```

## Performance Optimization Summary

### Latency Optimization Techniques
| Technique | Latency Reduction | Implementation Effort |
|-----------|------------------|----------------------|
| Embedding Caching | 40-60% | Low |
| Approximate Search | 20-40% | Medium |
| Query Preprocessing | 10-20% | Low |
| Parallel Retrieval | 30-50% | Medium |
| Result Caching | 50-80% | Low |

### Accuracy Improvement Methods
| Method | Accuracy Gain | Cost Impact |
|--------|---------------|-------------|
| Domain Fine-tuning | +15-25% | High |
| Hierarchical RAG | +10-20% | Medium |
| Multi-query RAG | +8-15% | Low |
| Reranking | +5-12% | Medium |
| Feedback Learning | +8-18% | Medium |

### Cost Optimization Strategies
| Strategy | Cost Reduction | Performance Impact |
|----------|----------------|-------------------|
| Local Embeddings | 60-80% | -5 to -15% |
| Smaller Models | 40-70% | -10 to -25% |
| Caching | 30-50% | +10 to +30% |
| Batch Processing | 20-40% | Latency +50-100% |
| Spot Instances | 50-70% | Availability -1 to -3% |
