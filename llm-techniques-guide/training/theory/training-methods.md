# Training Techniques - Theory

## Pre-training Methods

### Autoregressive Language Modeling
**Concept**: Predict the next token given previous tokens in a sequence.

**Mathematical Foundation**:
```
P(x₁, x₂, ..., xₙ) = ∏ᵢ₌₁ⁿ P(xᵢ | x₁, ..., xᵢ₋₁)
```

**Key Characteristics**:
- Unidirectional attention (left-to-right)
- Causal masking prevents future token access
- Used in GPT family models
- Excellent for text generation tasks

### Masked Language Modeling (MLM)
**Concept**: Predict masked tokens using bidirectional context.

**Process**:
1. Randomly mask 15% of input tokens
2. Replace 80% with [MASK], 10% with random tokens, 10% unchanged
3. Predict original tokens using full context

**Advantages**:
- Bidirectional understanding
- Better representation learning
- Effective for understanding tasks

### Next Sentence Prediction (NSP)
**Concept**: Determine if sentence B follows sentence A.

**Training Data**:
- 50% actual consecutive sentences (positive)
- 50% random sentence pairs (negative)

**Purpose**: Learn sentence-level relationships and discourse understanding.

## Fine-tuning Strategies

### Supervised Fine-tuning (SFT)
**Process**:
1. Start with pre-trained model
2. Train on task-specific labeled data
3. Use smaller learning rate than pre-training
4. Fine-tune all or subset of parameters

**Best Practices**:
- Gradual unfreezing of layers
- Learning rate scheduling
- Early stopping to prevent overfitting

### Instruction Tuning
**Concept**: Train models to follow natural language instructions.

**Data Format**:
```
Instruction: Translate the following English text to French
Input: Hello, how are you?
Output: Bonjour, comment allez-vous?
```

**Benefits**:
- Zero-shot task generalization
- Better human instruction following
- Improved reasoning capabilities

### Multi-task Fine-tuning
**Approach**: Train on multiple tasks simultaneously.

**Advantages**:
- Knowledge transfer between tasks
- Better generalization
- Reduced catastrophic forgetting

**Challenges**:
- Task interference
- Balancing task weights
- Computational complexity

## Advanced Training Methods

### Reinforcement Learning from Human Feedback (RLHF)

**Three-Stage Process**:

1. **Supervised Fine-tuning**: Train on high-quality demonstrations
2. **Reward Model Training**: Train model to predict human preferences
3. **RL Optimization**: Use PPO to optimize policy against reward model

**Mathematical Framework**:
```
Reward Model: r(x, y) = human preference score
Policy Optimization: max E[r(x, π(x))] - β * KL(π, π_ref)
```

**Benefits**:
- Alignment with human values
- Reduced harmful outputs
- Better instruction following

### Constitutional AI
**Concept**: Train AI to follow a set of principles (constitution).

**Process**:
1. Generate responses to prompts
2. Critique responses against constitutional principles
3. Revise responses based on critiques
4. Train on revised responses

**Advantages**:
- Scalable oversight
- Reduced need for human feedback
- Consistent ethical behavior

### Parameter-Efficient Fine-tuning

#### Low-Rank Adaptation (LoRA)
**Concept**: Add trainable low-rank matrices to existing weights.

**Mathematical Formulation**:
```
W = W₀ + ΔW = W₀ + BA
where B ∈ ℝᵈˣʳ, A ∈ ℝʳˣᵏ, r << min(d,k)
```

**Benefits**:
- Drastically reduced trainable parameters
- Faster training and inference
- Easy to switch between tasks

#### Adapters
**Concept**: Insert small neural networks between transformer layers.

**Architecture**:
- Bottleneck structure (down-project → activation → up-project)
- Skip connections around adapter modules
- Layer normalization

**Advantages**:
- Modular task-specific components
- Minimal impact on original model
- Easy deployment and switching

### Quantization-Aware Training (QAT)
**Concept**: Simulate quantization effects during training.

**Process**:
1. Insert fake quantization nodes in forward pass
2. Use straight-through estimator for gradients
3. Train with quantization noise
4. Deploy with actual quantization

**Benefits**:
- Better accuracy than post-training quantization
- Hardware-aware optimization
- Reduced deployment model size

## Training Considerations

### Data Quality and Preprocessing
- Deduplication to prevent memorization
- Content filtering for safety
- Tokenization strategy selection
- Data mixture balancing

### Computational Efficiency
- Gradient checkpointing for memory
- Mixed precision training (FP16/BF16)
- Distributed training strategies
- Efficient attention implementations

### Evaluation and Monitoring
- Perplexity tracking during training
- Downstream task evaluation
- Loss curve analysis
- Gradient norm monitoring

### Common Challenges
- Catastrophic forgetting in fine-tuning
- Mode collapse in generation
- Training instability at scale
- Alignment tax (performance degradation from safety training)

## Recent Developments

### Scaling Laws
- Relationship between model size, data, and performance
- Optimal compute allocation strategies
- Emergent abilities at scale

### Training Efficiency
- Gradient compression techniques
- Sparse training methods
- Progressive training strategies
- Curriculum learning approaches
