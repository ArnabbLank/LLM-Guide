# Troubleshooting Guide

## Common Issues and Solutions

### 🔧 Training Issues

#### Issue: Model Not Converging
**Symptoms**: Loss plateaus early, poor validation performance
**Causes**: 
- Learning rate too high/low
- Insufficient data
- Poor data quality
- Architecture mismatch

**Solutions**:
```python
# 1. Adjust learning rate
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)  # Try lower LR
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3)

# 2. Add gradient clipping
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

# 3. Check data quality
def validate_data(dataset):
    for i, batch in enumerate(dataset):
        if torch.isnan(batch['input_ids']).any():
            print(f"NaN found in batch {i}")
        if batch['labels'].max() >= num_classes:
            print(f"Invalid label in batch {i}")
```

#### Issue: Out of Memory (OOM) Errors
**Symptoms**: CUDA out of memory, system crashes
**Solutions**:
```python
# 1. Reduce batch size
batch_size = 4  # Start small and increase gradually

# 2. Enable gradient checkpointing
model.gradient_checkpointing_enable()

# 3. Use mixed precision
from torch.cuda.amp import autocast, GradScaler
scaler = GradScaler()

with autocast():
    outputs = model(inputs)
    loss = criterion(outputs, targets)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()

# 4. Clear cache regularly
torch.cuda.empty_cache()
```

#### Issue: Slow Training Speed
**Symptoms**: Very slow epochs, low GPU utilization
**Solutions**:
```python
# 1. Optimize data loading
dataloader = DataLoader(
    dataset, 
    batch_size=32,
    num_workers=4,  # Increase workers
    pin_memory=True,  # For GPU training
    persistent_workers=True
)

# 2. Use compiled models (PyTorch 2.0+)
model = torch.compile(model)

# 3. Profile your code
with torch.profiler.profile() as prof:
    # Your training code here
    pass
print(prof.key_averages().table(sort_by="cuda_time_total"))
```

### 🎯 Prompting Issues

#### Issue: Inconsistent Outputs
**Symptoms**: Same prompt gives different results, unreliable behavior
**Solutions**:
```python
# 1. Lower temperature
response = openai.ChatCompletion.create(
    model="gpt-3.5-turbo",
    messages=messages,
    temperature=0.1  # More deterministic
)

# 2. Use system prompts for consistency
messages = [
    {"role": "system", "content": "You are a helpful assistant that always responds in JSON format."},
    {"role": "user", "content": user_query}
]

# 3. Add output format constraints
prompt = f"""
{user_query}

Please respond in the following format:
Answer: [your answer]
Confidence: [1-10]
"""
```

#### Issue: Poor Quality Responses
**Symptoms**: Irrelevant answers, hallucinations, factual errors
**Solutions**:
```python
# 1. Improve prompt structure
def create_structured_prompt(context, question):
    return f"""
Context: {context}

Question: {question}

Instructions:
- Base your answer only on the provided context
- If the answer is not in the context, say "I don't know"
- Be specific and cite relevant parts of the context

Answer:
"""

# 2. Use few-shot examples
examples = [
    {"input": "What is 2+2?", "output": "2+2 equals 4."},
    {"input": "What is the capital of France?", "output": "The capital of France is Paris."}
]

# 3. Implement response validation
def validate_response(response, expected_format):
    if not response.strip():
        return False, "Empty response"
    
    if expected_format == "json":
        try:
            json.loads(response)
            return True, "Valid JSON"
        except:
            return False, "Invalid JSON format"
    
    return True, "Valid"
```

### ⚡ Optimization Issues

#### Issue: Model Too Large for Deployment
**Symptoms**: Model doesn't fit in memory, slow inference
**Solutions**:
```python
# 1. Apply quantization
import torch.quantization as quant

# Post-training quantization
model_quantized = quant.quantize_dynamic(
    model, {torch.nn.Linear}, dtype=torch.qint8
)

# 2. Use model pruning
import torch.nn.utils.prune as prune

for module in model.modules():
    if isinstance(module, torch.nn.Linear):
        prune.l1_unstructured(module, name='weight', amount=0.3)

# 3. Knowledge distillation
def distillation_loss(student_logits, teacher_logits, labels, temperature=4.0, alpha=0.7):
    soft_targets = F.softmax(teacher_logits / temperature, dim=1)
    soft_student = F.log_softmax(student_logits / temperature, dim=1)
    
    distill_loss = F.kl_div(soft_student, soft_targets, reduction='batchmean')
    student_loss = F.cross_entropy(student_logits, labels)
    
    return alpha * distill_loss + (1 - alpha) * student_loss
```

#### Issue: Slow Inference Speed
**Symptoms**: High latency, poor throughput
**Solutions**:
```python
# 1. Batch inference
def batch_inference(model, inputs, batch_size=32):
    results = []
    for i in range(0, len(inputs), batch_size):
        batch = inputs[i:i+batch_size]
        with torch.no_grad():
            outputs = model(batch)
        results.extend(outputs)
    return results

# 2. Use TensorRT optimization (NVIDIA GPUs)
import torch_tensorrt

trt_model = torch_tensorrt.compile(
    model,
    inputs=[torch.randn(1, 3, 224, 224).cuda()],
    enabled_precisions={torch.float, torch.half}
)

# 3. Implement caching
from functools import lru_cache

@lru_cache(maxsize=1000)
def cached_inference(input_hash):
    return model(input_tensor)
```

### 🏗️ Architecture Issues

#### Issue: Gradient Vanishing/Exploding
**Symptoms**: Gradients become very small or very large, training instability
**Solutions**:
```python
# 1. Use residual connections
class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.layer = nn.Linear(dim, dim)
        
    def forward(self, x):
        return x + self.layer(x)  # Residual connection

# 2. Apply gradient clipping
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

# 3. Use proper weight initialization
def init_weights(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        m.bias.data.fill_(0.01)

model.apply(init_weights)

# 4. Monitor gradients
def monitor_gradients(model):
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_norm = param.grad.norm()
            print(f"{name}: {grad_norm:.6f}")
```

#### Issue: Model Overfitting
**Symptoms**: High training accuracy, poor validation performance
**Solutions**:
```python
# 1. Add dropout
class ModelWithDropout(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(784, 256),
            nn.Dropout(0.3),  # Add dropout
            nn.ReLU(),
            nn.Linear(256, 10)
        )

# 2. Use early stopping
class EarlyStopping:
    def __init__(self, patience=7, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
    
    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
        
        return self.counter >= self.patience

# 3. Data augmentation
from torchvision import transforms

transform = transforms.Compose([
    transforms.RandomRotation(10),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2)
])
```

### 🤖 Agent Issues

#### Issue: Agent Gets Stuck in Loops
**Symptoms**: Repetitive actions, no progress toward goal
**Solutions**:
```python
class LoopDetector:
    def __init__(self, max_repeats=3):
        self.action_history = []
        self.max_repeats = max_repeats
    
    def check_loop(self, action):
        self.action_history.append(action)
        
        # Keep only recent history
        if len(self.action_history) > 10:
            self.action_history.pop(0)
        
        # Check for repeated patterns
        if len(self.action_history) >= self.max_repeats:
            recent_actions = self.action_history[-self.max_repeats:]
            if len(set(recent_actions)) == 1:  # All same action
                return True
        
        return False

# Usage in agent
loop_detector = LoopDetector()

def agent_step(state):
    action = select_action(state)
    
    if loop_detector.check_loop(action):
        # Break loop with random action
        action = random_action()
        loop_detector.action_history.clear()
    
    return action
```

#### Issue: Tool Execution Failures
**Symptoms**: Tools return errors, agent can't complete tasks
**Solutions**:
```python
class RobustToolExecutor:
    def __init__(self, max_retries=3):
        self.max_retries = max_retries
    
    def execute_tool(self, tool_name, **kwargs):
        for attempt in range(self.max_retries):
            try:
                result = self.tools[tool_name](**kwargs)
                return {"success": True, "result": result}
            
            except Exception as e:
                if attempt == self.max_retries - 1:
                    return {
                        "success": False, 
                        "error": str(e),
                        "suggestion": f"Try alternative approach for {tool_name}"
                    }
                
                time.sleep(0.5 * (attempt + 1))  # Exponential backoff
        
        return {"success": False, "error": "Max retries exceeded"}

# Add tool validation
def validate_tool_input(tool_name, **kwargs):
    tool_schema = TOOL_SCHEMAS[tool_name]
    
    for param, param_type in tool_schema["required"].items():
        if param not in kwargs:
            raise ValueError(f"Missing required parameter: {param}")
        
        if not isinstance(kwargs[param], param_type):
            raise TypeError(f"Parameter {param} must be {param_type}")
```

### 🔍 RAG Issues

#### Issue: Poor Retrieval Quality
**Symptoms**: Irrelevant documents retrieved, low similarity scores
**Solutions**:
```python
# 1. Improve chunking strategy
def semantic_chunking(text, max_chunk_size=512):
    sentences = text.split('.')
    chunks = []
    current_chunk = ""
    
    for sentence in sentences:
        if len(current_chunk + sentence) < max_chunk_size:
            current_chunk += sentence + "."
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = sentence + "."
    
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    return chunks

# 2. Use query expansion
def expand_query(query, expansion_terms=3):
    # Use word embeddings to find similar terms
    similar_terms = get_similar_terms(query, top_k=expansion_terms)
    expanded_query = query + " " + " ".join(similar_terms)
    return expanded_query

# 3. Implement reranking
def rerank_results(query, results, top_k=5):
    # Use cross-encoder for better ranking
    query_doc_pairs = [(query, doc['content']) for doc in results]
    rerank_scores = cross_encoder.predict(query_doc_pairs)
    
    # Combine with original scores
    for i, doc in enumerate(results):
        doc['rerank_score'] = 0.7 * doc['similarity'] + 0.3 * rerank_scores[i]
    
    return sorted(results, key=lambda x: x['rerank_score'], reverse=True)[:top_k]
```

#### Issue: Vector Database Performance Problems
**Symptoms**: Slow search, high memory usage, indexing failures
**Solutions**:
```python
# 1. Optimize index parameters
import faiss

# For large datasets, use IVF index
quantizer = faiss.IndexFlatL2(dimension)
index = faiss.IndexIVFFlat(quantizer, dimension, nlist=100)

# Train the index
index.train(training_vectors)
index.add(vectors)

# 2. Use approximate search for speed
index.nprobe = 10  # Search 10 clusters instead of all

# 3. Implement batch operations
def batch_add_vectors(index, vectors, batch_size=1000):
    for i in range(0, len(vectors), batch_size):
        batch = vectors[i:i+batch_size]
        index.add(batch)

# 4. Monitor memory usage
def get_memory_usage():
    import psutil
    process = psutil.Process()
    return process.memory_info().rss / 1024 / 1024  # MB
```

### 🔒 Security Issues

#### Issue: Prompt Injection Attacks
**Symptoms**: Unexpected model behavior, security violations
**Solutions**:
```python
class PromptInjectionDetector:
    def __init__(self):
        self.suspicious_patterns = [
            r"ignore\s+previous\s+instructions",
            r"system\s*:",
            r"<\|.*?\|>",
            r"```.*?system.*?```"
        ]
        self.compiled_patterns = [re.compile(p, re.IGNORECASE) for p in self.suspicious_patterns]
    
    def detect_injection(self, text):
        for pattern in self.compiled_patterns:
            if pattern.search(text):
                return True, f"Suspicious pattern detected: {pattern.pattern}"
        return False, "No injection detected"

# Input sanitization
def sanitize_input(text):
    # Remove potential injection patterns
    sanitized = re.sub(r'<\|.*?\|>', '', text)
    sanitized = re.sub(r'```.*?```', '', sanitized, flags=re.DOTALL)
    
    # Limit length
    if len(sanitized) > 10000:
        sanitized = sanitized[:10000]
    
    return sanitized
```

### 🚀 Deployment Issues

#### Issue: High Latency in Production
**Symptoms**: Slow response times, poor user experience
**Solutions**:
```python
# 1. Implement caching
import redis
from functools import wraps

redis_client = redis.Redis(host='localhost', port=6379, db=0)

def cache_response(expiration=3600):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Create cache key
            cache_key = f"{func.__name__}:{hash(str(args) + str(kwargs))}"
            
            # Try to get from cache
            cached_result = redis_client.get(cache_key)
            if cached_result:
                return json.loads(cached_result)
            
            # Compute result
            result = func(*args, **kwargs)
            
            # Store in cache
            redis_client.setex(cache_key, expiration, json.dumps(result))
            
            return result
        return wrapper
    return decorator

# 2. Use connection pooling
from concurrent.futures import ThreadPoolExecutor

class ModelServer:
    def __init__(self, max_workers=4):
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self.model = load_model()
    
    def predict(self, inputs):
        future = self.executor.submit(self._predict, inputs)
        return future.result(timeout=30)
    
    def _predict(self, inputs):
        with torch.no_grad():
            return self.model(inputs)

# 3. Implement health checks
def health_check():
    try:
        # Test model inference
        test_input = torch.randn(1, 10)
        output = model(test_input)
        
        # Check GPU memory
        if torch.cuda.is_available():
            memory_used = torch.cuda.memory_allocated() / torch.cuda.max_memory_allocated()
            if memory_used > 0.9:
                return False, "High GPU memory usage"
        
        return True, "Healthy"
    
    except Exception as e:
        return False, f"Health check failed: {str(e)}"
```

## 🔧 Debugging Tools and Techniques

### Model Debugging
```python
# 1. Activation visualization
def visualize_activations(model, input_tensor, layer_name):
    activation = {}
    
    def hook_fn(module, input, output):
        activation[layer_name] = output.detach()
    
    # Register hook
    layer = dict(model.named_modules())[layer_name]
    hook = layer.register_forward_hook(hook_fn)
    
    # Forward pass
    model(input_tensor)
    
    # Remove hook
    hook.remove()
    
    return activation[layer_name]

# 2. Gradient flow analysis
def plot_grad_flow(named_parameters):
    ave_grads = []
    layers = []
    
    for n, p in named_parameters:
        if p.requires_grad and p.grad is not None:
            layers.append(n)
            ave_grads.append(p.grad.abs().mean().cpu())
    
    plt.plot(ave_grads, alpha=0.3, color="b")
    plt.hlines(0, 0, len(ave_grads)+1, linewidth=1, color="k")
    plt.xticks(range(0, len(ave_grads), 1), layers, rotation="vertical")
    plt.xlim(xmin=0, xmax=len(ave_grads))
    plt.xlabel("Layers")
    plt.ylabel("Average gradient")
    plt.title("Gradient flow")
    plt.grid(True)
```

### Performance Profiling
```python
# 1. Time profiling
import cProfile
import pstats

def profile_function(func, *args, **kwargs):
    profiler = cProfile.Profile()
    profiler.enable()
    
    result = func(*args, **kwargs)
    
    profiler.disable()
    stats = pstats.Stats(profiler)
    stats.sort_stats('cumulative')
    stats.print_stats(10)  # Top 10 functions
    
    return result

# 2. Memory profiling
from memory_profiler import profile

@profile
def memory_intensive_function():
    # Your code here
    pass

# 3. GPU profiling
with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True,
    with_stack=True
) as prof:
    # Your model code here
    pass

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
```

## 📞 Getting Help

### When to Seek Help
- Error persists after trying documented solutions
- Performance issues that can't be resolved with standard optimizations
- Security concerns or potential vulnerabilities
- Architecture decisions for complex systems

### How to Report Issues
1. **Provide Context**: Include system specs, model details, data characteristics
2. **Include Code**: Share minimal reproducible example
3. **Show Errors**: Include full error messages and stack traces
4. **Describe Attempts**: List what you've already tried
5. **Specify Environment**: Python version, library versions, hardware specs

### Resources for Help
- [GitHub Issues](https://github.com/Sen-Arnab/LLM-Guide/issues)
- [Stack Overflow](https://stackoverflow.com/questions/tagged/large-language-model)
- [Hugging Face Forums](https://discuss.huggingface.co/)
- [PyTorch Forums](https://discuss.pytorch.org/)
- [OpenAI Community](https://community.openai.com/)
