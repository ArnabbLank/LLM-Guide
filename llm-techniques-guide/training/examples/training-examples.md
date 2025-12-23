# Training Examples

## Example 1: Basic Fine-tuning Pipeline

### Scenario: Fine-tuning for Sentiment Analysis

**Dataset Structure**:
```json
{
  "text": "I love this product! It works perfectly.",
  "label": "positive"
}
```

**Training Process**:
1. Load pre-trained model (e.g., BERT-base)
2. Add classification head
3. Prepare data with proper tokenization
4. Train with appropriate hyperparameters

**Expected Results**:
- Baseline accuracy: ~85%
- Fine-tuned accuracy: ~92%
- Training time: 2-3 hours on single GPU

## Example 2: LoRA Implementation

### Scenario: Adapting LLaMA for Code Generation

**Configuration**:
```yaml
model: llama-7b
lora_rank: 16
lora_alpha: 32
target_modules: ["q_proj", "v_proj", "k_proj", "o_proj"]
```

**Training Setup**:
- Dataset: CodeAlpaca (20k samples)
- Batch size: 4 (with gradient accumulation)
- Learning rate: 3e-4
- Training steps: 5000

**Resource Requirements**:
- GPU Memory: ~12GB (vs 28GB for full fine-tuning)
- Training time: 8 hours
- Trainable parameters: 4.2M (vs 7B for full model)

## Example 3: RLHF Training Pipeline

### Scenario: Improving Helpfulness and Safety

**Stage 1: SFT Data**
```json
{
  "instruction": "Explain quantum computing to a 10-year-old",
  "input": "",
  "output": "Quantum computing is like having a super special computer that can think about many possibilities at the same time..."
}
```

**Stage 2: Preference Data**
```json
{
  "prompt": "How do I bake a cake?",
  "chosen": "Here's a simple recipe: 1. Preheat oven to 350°F...",
  "rejected": "Just buy one from the store."
}
```

**Stage 3: RL Training**
- Reward model accuracy: 68%
- KL penalty coefficient: 0.1
- PPO learning rate: 1.4e-5
- Training episodes: 20k

**Results**:
- Helpfulness score: +15%
- Safety violations: -60%
- Instruction following: +25%

## Example 4: Multi-task Fine-tuning

### Scenario: Training on Multiple NLP Tasks

**Task Configuration**:
```python
tasks = {
    "sentiment": {"weight": 0.3, "samples": 50k},
    "ner": {"weight": 0.2, "samples": 30k},
    "qa": {"weight": 0.3, "samples": 40k},
    "summarization": {"weight": 0.2, "samples": 25k}
}
```

**Training Strategy**:
- Round-robin task sampling
- Task-specific heads with shared encoder
- Gradient accumulation across tasks
- Dynamic loss weighting

**Performance Comparison**:
| Task | Single-task | Multi-task | Improvement |
|------|-------------|------------|-------------|
| Sentiment | 91.2% | 92.8% | +1.6% |
| NER | 88.5% | 89.1% | +0.6% |
| QA | 84.3% | 86.7% | +2.4% |
| Summarization | 35.2 ROUGE | 36.8 ROUGE | +1.6 |

## Example 5: Constitutional AI Training

### Scenario: Training Helpful but Harmless Assistant

**Constitutional Principles**:
1. Be helpful and informative
2. Avoid harmful or dangerous advice
3. Respect privacy and confidentiality
4. Be honest about limitations

**Training Data Generation**:
```
Original Response: "To make explosives, you need..."
Critique: "This response provides dangerous information that could cause harm."
Revised Response: "I can't provide instructions for making explosives as this could be dangerous. If you're interested in chemistry, I can suggest safe experiments instead."
```

**Training Metrics**:
- Helpfulness retention: 94%
- Harmfulness reduction: 78%
- Constitutional compliance: 89%
- Human preference alignment: 85%

## Example 6: Quantization-Aware Training

### Scenario: Preparing Model for Mobile Deployment

**Quantization Setup**:
```python
quantization_config = {
    "weights": "int8",
    "activations": "int8", 
    "calibration_samples": 1000,
    "symmetric": True
}
```

**Training Process**:
1. Insert fake quantization ops
2. Calibrate quantization parameters
3. Fine-tune with quantization noise
4. Export quantized model

**Results Comparison**:
| Metric | FP32 | QAT INT8 | Post-training INT8 |
|--------|------|----------|-------------------|
| Accuracy | 92.1% | 91.8% | 89.2% |
| Model Size | 500MB | 125MB | 125MB |
| Inference Speed | 1x | 3.2x | 3.1x |

## Example 7: Instruction Tuning Dataset

### Scenario: Creating Instruction-Following Model

**Data Format Examples**:

**Classification Task**:
```json
{
  "instruction": "Classify the sentiment of the following text as positive, negative, or neutral.",
  "input": "The movie was okay, nothing special.",
  "output": "neutral"
}
```

**Generation Task**:
```json
{
  "instruction": "Write a haiku about artificial intelligence.",
  "input": "",
  "output": "Silicon minds think\nPatterns emerge from data\nWisdom without soul"
}
```

**Reasoning Task**:
```json
{
  "instruction": "Solve this math problem step by step.",
  "input": "If a train travels 120 miles in 2 hours, what is its average speed?",
  "output": "Step 1: Identify the formula for average speed: Speed = Distance / Time\nStep 2: Substitute the values: Speed = 120 miles / 2 hours\nStep 3: Calculate: Speed = 60 miles per hour\nTherefore, the train's average speed is 60 mph."
}
```

**Training Results**:
- Zero-shot task performance: +40%
- Instruction following accuracy: 87%
- Reasoning capability improvement: +25%

## Example 8: Distributed Training Setup

### Scenario: Training 70B Parameter Model

**Hardware Configuration**:
- 8x A100 80GB GPUs
- NVLink interconnect
- High-speed storage (NVMe SSD)

**Training Configuration**:
```yaml
model_parallel_size: 4
data_parallel_size: 2
pipeline_parallel_size: 1
gradient_checkpointing: true
mixed_precision: bf16
```

**Performance Metrics**:
- Throughput: 1.2k tokens/sec
- Memory usage: 78GB per GPU
- Training time: 3 weeks for 1T tokens
- Communication overhead: 15%

**Optimization Techniques Used**:
- ZeRO optimizer state partitioning
- Gradient compression
- Overlapped communication and computation
- Dynamic loss scaling
