# Optimization Examples

## Example 1: Model Quantization Pipeline

### Scenario: Deploying BERT for Mobile Inference

**Original Model Stats**:
- Size: 440MB (FP32)
- Inference time: 1.2s per sample
- Memory usage: 1.8GB
- Accuracy: 92.3%

**Quantization Process**:

**Step 1: Post-Training Quantization (PTQ)**
```python
# Convert to INT8
quantized_model = torch.quantization.quantize_dynamic(
    model, {torch.nn.Linear}, dtype=torch.qint8
)
```

**Results**:
- Size: 110MB (4x reduction)
- Inference time: 0.8s (1.5x speedup)
- Memory usage: 0.6GB (3x reduction)
- Accuracy: 91.8% (-0.5%)

**Step 2: Quantization-Aware Training (QAT)**
```python
# Fine-tune with quantization simulation
model.qconfig = torch.quantization.get_default_qat_qconfig('fbgemm')
prepared_model = torch.quantization.prepare_qat(model)
# Train for 3 epochs
quantized_model = torch.quantization.convert(prepared_model)
```

**Final Results**:
- Size: 110MB
- Inference time: 0.7s (1.7x speedup)
- Memory usage: 0.5GB (3.6x reduction)
- Accuracy: 92.1% (-0.2%)

## Example 2: Model Pruning Implementation

### Scenario: Compressing GPT-2 for Edge Deployment

**Baseline Performance**:
- Parameters: 124M
- Model size: 500MB
- Perplexity: 29.4
- Inference speed: 45 tokens/sec

**Pruning Strategy**:

**Phase 1: Magnitude-Based Pruning (50% sparsity)**
```python
import torch.nn.utils.prune as prune

# Prune 50% of weights in each linear layer
for module in model.modules():
    if isinstance(module, torch.nn.Linear):
        prune.l1_unstructured(module, name='weight', amount=0.5)
```

**Results after Phase 1**:
- Effective parameters: 62M (50% reduction)
- Model size: 250MB (compressed)
- Perplexity: 31.2 (+1.8)
- Inference speed: 52 tokens/sec (+15%)

**Phase 2: Structured Pruning (Channel-wise)**
```python
# Remove 25% of attention heads and FFN dimensions
pruned_config = {
    'n_head': 8,  # from 12
    'n_embd': 576,  # from 768
    'n_layer': 10  # from 12
}
```

**Final Results**:
- Parameters: 45M (64% reduction)
- Model size: 180MB (64% reduction)
- Perplexity: 33.1 (+3.7)
- Inference speed: 78 tokens/sec (+73%)

## Example 3: Knowledge Distillation Process

### Scenario: Creating Lightweight BERT for Production

**Teacher Model**: BERT-Large (340M parameters)
- Accuracy on GLUE: 84.6%
- Inference time: 89ms
- Memory: 1.3GB

**Student Model**: DistilBERT (66M parameters)
- Target: Maintain >95% of teacher performance
- Constraint: <100MB model size

**Distillation Process**:

**Step 1: Architecture Design**
```python
student_config = {
    'hidden_size': 768,
    'num_hidden_layers': 6,  # vs 24 in teacher
    'num_attention_heads': 12,
    'intermediate_size': 3072
}
```

**Step 2: Training with Multiple Loss Components**
```python
# Combined loss function
total_loss = (
    0.5 * task_loss +  # Task-specific loss
    0.4 * distillation_loss +  # KL divergence from teacher
    0.1 * attention_loss  # Attention transfer loss
)
```

**Training Results by Epoch**:
| Epoch | Task Accuracy | Distillation Loss | Model Size |
|-------|---------------|-------------------|------------|
| 1 | 76.2% | 2.34 | 66M params |
| 3 | 81.5% | 1.87 | 66M params |
| 5 | 83.1% | 1.52 | 66M params |
| 10 | 84.0% | 1.31 | 66M params |

**Final Performance**:
- Accuracy: 84.0% (99.3% of teacher)
- Inference time: 31ms (2.9x speedup)
- Memory: 250MB (5.2x reduction)
- Model size: 66MB

## Example 4: Inference Optimization Pipeline

### Scenario: Optimizing T5 for Real-time Translation

**Baseline Performance**:
- Model: T5-base (220M parameters)
- Translation quality: 28.4 BLEU
- Latency: 2.3s per sentence
- Throughput: 12 sentences/minute

**Optimization Strategy**:

**Step 1: KV-Cache Optimization**
```python
# Implement efficient KV caching
class OptimizedT5Decoder:
    def __init__(self):
        self.kv_cache = {}
    
    def forward_with_cache(self, input_ids, past_key_values=None):
        # Reuse cached key-value pairs
        if past_key_values is not None:
            # Only compute for new tokens
            new_outputs = self.compute_new_tokens(input_ids[:, -1:])
            return self.combine_with_cache(new_outputs, past_key_values)
```

**Results after KV-Cache**:
- Latency: 1.4s (-39%)
- Memory usage: 1.2GB (vs 2.1GB)
- Translation quality: 28.4 BLEU (unchanged)

**Step 2: Dynamic Batching**
```python
class DynamicBatcher:
    def __init__(self, max_batch_size=8, max_wait_time=50):
        self.batch_queue = []
        self.max_batch_size = max_batch_size
        self.max_wait_time = max_wait_time
    
    def add_request(self, request):
        self.batch_queue.append(request)
        if len(self.batch_queue) >= self.max_batch_size:
            return self.process_batch()
```

**Results after Dynamic Batching**:
- Throughput: 45 sentences/minute (+275%)
- Average latency: 0.8s per sentence
- GPU utilization: 85% (vs 34%)

**Step 3: Mixed Precision Inference**
```python
# Enable FP16 inference
model = model.half()
torch.backends.cudnn.benchmark = True

# Use automatic mixed precision
with torch.cuda.amp.autocast():
    outputs = model(input_ids)
```

**Final Optimized Performance**:
- Latency: 0.6s per sentence (74% improvement)
- Throughput: 67 sentences/minute (458% improvement)
- Memory usage: 0.8GB (62% reduction)
- Translation quality: 28.2 BLEU (-0.7%)
- GPU utilization: 92%

## Example 5: Memory Optimization for Large Models

### Scenario: Training 7B Parameter Model on Limited Hardware

**Challenge**: Train LLaMA-7B on 4x RTX 3090 (24GB each)
**Constraint**: 96GB total GPU memory
**Model requirements**: ~28GB for parameters + gradients + optimizer states

**Memory Optimization Strategy**:

**Step 1: Gradient Checkpointing**
```python
# Trade computation for memory
model.gradient_checkpointing_enable()

# Memory savings: ~40% activation memory
# Cost: ~30% increase in training time
```

**Memory Usage**:
- Before: 45GB (activations) + 28GB (model) = 73GB
- After: 27GB (activations) + 28GB (model) = 55GB

**Step 2: ZeRO Stage 2 (Gradient Partitioning)**
```python
from deepspeed import zero

zero_config = {
    "stage": 2,
    "partition_gradients": True,
    "contiguous_gradients": True,
    "overlap_comm": True
}
```

**Memory Distribution Across 4 GPUs**:
- GPU 0: 14GB (model shard + gradients)
- GPU 1: 14GB (model shard + gradients)
- GPU 2: 14GB (model shard + gradients)
- GPU 3: 14GB (model shard + gradients)
- Total: 56GB (fits in 96GB budget)

**Step 3: CPU Offloading**
```python
# Offload optimizer states to CPU
offload_config = {
    "device": "cpu",
    "pin_memory": True,
    "buffer_count": 4
}
```

**Final Memory Usage**:
- GPU memory: 42GB total (10.5GB per GPU)
- CPU memory: 28GB (optimizer states)
- Training speed: 85% of baseline
- Memory efficiency: 2.3x improvement

## Example 6: Batch Processing Optimization

### Scenario: Optimizing Document Classification Service

**Initial Setup**:
- Model: RoBERTa-large
- Input: Variable length documents (50-2000 tokens)
- Throughput requirement: 1000 docs/minute
- Latency requirement: <5s per batch

**Problem**: Naive batching with padding leads to 70% wasted computation

**Optimization Approach**:

**Step 1: Length-based Bucketing**
```python
def create_buckets(documents):
    buckets = {
        'short': [],    # 0-256 tokens
        'medium': [],   # 257-512 tokens
        'long': [],     # 513-1024 tokens
        'extra_long': [] # 1025+ tokens
    }
    
    for doc in documents:
        length = len(doc.split())
        if length <= 256:
            buckets['short'].append(doc)
        elif length <= 512:
            buckets['medium'].append(doc)
        # ... etc
    
    return buckets
```

**Results after Bucketing**:
- Padding overhead: 15% (vs 70%)
- Throughput: 650 docs/minute (+18%)
- GPU utilization: 78% (vs 45%)

**Step 2: Dynamic Batch Size Adjustment**
```python
class AdaptiveBatcher:
    def __init__(self):
        self.batch_sizes = {
            'short': 32,
            'medium': 16,
            'long': 8,
            'extra_long': 4
        }
    
    def get_optimal_batch_size(self, bucket_type, current_memory):
        base_size = self.batch_sizes[bucket_type]
        if current_memory > 0.8:  # 80% memory usage
            return max(1, base_size // 2)
        return base_size
```

**Step 3: Asynchronous Processing**
```python
import asyncio
from concurrent.futures import ThreadPoolExecutor

async def process_documents_async(documents):
    buckets = create_buckets(documents)
    
    tasks = []
    for bucket_type, docs in buckets.items():
        if docs:
            task = asyncio.create_task(
                process_bucket(bucket_type, docs)
            )
            tasks.append(task)
    
    results = await asyncio.gather(*tasks)
    return combine_results(results)
```

**Final Performance**:
- Throughput: 1,200 docs/minute (+73%)
- Average latency: 2.1s per batch
- GPU utilization: 94%
- Memory efficiency: 85%
- Cost per document: 40% reduction

## Example 7: Edge Deployment Optimization

### Scenario: Deploying Sentiment Analysis on Mobile Devices

**Target Device**: iPhone 12 Pro
- RAM: 6GB
- Neural Engine: 16-core
- Storage: Limited to 50MB for model

**Model Requirements**:
- Accuracy: >90% on sentiment classification
- Inference time: <100ms
- Model size: <50MB
- Power consumption: Minimal battery impact

**Optimization Pipeline**:

**Step 1: Model Selection and Pruning**
```python
# Start with MobileBERT (25M parameters)
base_model = MobileBERT.from_pretrained('google/mobilebert-uncased')

# Apply structured pruning
pruned_model = prune_model(
    base_model,
    target_sparsity=0.6,
    structured=True
)
```

**Step 2: Quantization for Mobile**
```python
# INT8 quantization with calibration
calibration_dataset = load_mobile_calibration_data()

quantized_model = torch.quantization.quantize_dynamic(
    pruned_model,
    {torch.nn.Linear, torch.nn.Conv1d},
    dtype=torch.qint8
)
```

**Step 3: Core ML Conversion**
```python
import coremltools as ct

# Convert to Core ML format
coreml_model = ct.convert(
    quantized_model,
    inputs=[ct.TensorType(shape=(1, 128), dtype=np.int32)],
    compute_units=ct.ComputeUnit.ALL  # Use Neural Engine
)

# Optimize for deployment
coreml_model = ct.optimize.coreml.palettize_weights(
    coreml_model, 
    nbits=4
)
```

**Performance Results**:

| Metric | Original | Pruned | Quantized | Core ML |
|--------|----------|--------|-----------|---------|
| Model Size | 95MB | 38MB | 24MB | 18MB |
| Accuracy | 92.1% | 91.3% | 90.8% | 90.6% |
| Inference Time | 340ms | 180ms | 95ms | 45ms |
| Memory Usage | 180MB | 85MB | 45MB | 32MB |
| Power Draw | High | Medium | Low | Very Low |

**Final Deployment Stats**:
- Model size: 18MB (81% reduction)
- Inference time: 45ms (87% improvement)
- Accuracy: 90.6% (meets requirement)
- Battery impact: <2% per 1000 inferences
- Neural Engine utilization: 95%

## Performance Summary

| Optimization Technique | Typical Size Reduction | Speed Improvement | Accuracy Impact |
|------------------------|------------------------|-------------------|-----------------|
| Post-Training Quantization | 75% | 1.5-3x | -1 to -3% |
| Quantization-Aware Training | 75% | 1.5-3x | -0.5 to -1% |
| Magnitude Pruning | 50-90% | 1.2-2x | -2 to -5% |
| Structured Pruning | 30-70% | 1.5-3x | -1 to -3% |
| Knowledge Distillation | 60-80% | 2-5x | -1 to -2% |
| KV-Cache Optimization | 0% | 2-4x | 0% |
| Dynamic Batching | 0% | 2-10x | 0% |
| Mixed Precision | 50% | 1.3-2x | -0.1 to -0.5% |

## Best Practices

### Optimization Order
1. **Baseline measurement** - Establish performance metrics
2. **Architecture optimization** - Choose efficient base model
3. **Training optimization** - Efficient training procedures
4. **Post-training optimization** - Quantization, pruning
5. **Inference optimization** - Batching, caching, hardware
6. **Deployment optimization** - Platform-specific optimizations

### Quality Preservation
- Always validate on representative test sets
- Use gradual optimization (don't apply all techniques at once)
- Implement quality gates at each optimization step
- Consider task-specific accuracy requirements
- Monitor for edge case degradation

### Production Considerations
- Profile real-world workloads, not synthetic benchmarks
- Consider total cost of ownership (compute + storage + bandwidth)
- Plan for model updates and versioning
- Implement A/B testing for optimization validation
- Monitor performance degradation over time
