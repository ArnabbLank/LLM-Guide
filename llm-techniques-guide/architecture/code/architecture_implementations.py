"""
Architecture Innovations - Code Implementations
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, List
import numpy as np
from dataclasses import dataclass

# ============================================================================
# 1. Sparse Attention Implementations
# ============================================================================

class SparseAttention(nn.Module):
    """Longformer-style sparse attention implementation"""
    
    def __init__(self, hidden_size: int, num_heads: int, window_size: int = 256, 
                 global_size: int = 512, stride: int = 64):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.window_size = window_size
        self.global_size = global_size
        self.stride = stride
        
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
    
    def create_sparse_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Create sparse attention mask"""
        
        mask = torch.zeros(seq_len, seq_len, device=device, dtype=torch.bool)
        
        # Global attention for first tokens
        mask[:self.global_size, :] = True
        mask[:, :self.global_size] = True
        
        # Local sliding window attention
        for i in range(seq_len):
            start = max(0, i - self.window_size // 2)
            end = min(seq_len, i + self.window_size // 2 + 1)
            mask[i, start:end] = True
        
        # Strided attention for long-range dependencies
        for i in range(0, seq_len, self.stride):
            mask[:, i] = True
            mask[i, :] = True
        
        return mask
    
    def forward(self, hidden_states: torch.Tensor, 
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        
        batch_size, seq_len, _ = hidden_states.shape
        
        # Project to Q, K, V
        q = self.q_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim)
        
        # Transpose for attention computation
        q = q.transpose(1, 2)  # [batch, heads, seq_len, head_dim]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        # Create sparse attention mask
        sparse_mask = self.create_sparse_mask(seq_len, hidden_states.device)
        
        # Compute attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # Apply sparse mask
        scores = scores.masked_fill(~sparse_mask.unsqueeze(0).unsqueeze(0), float('-inf'))
        
        # Apply attention mask if provided
        if attention_mask is not None:
            scores = scores.masked_fill(attention_mask.unsqueeze(1).unsqueeze(1) == 0, float('-inf'))
        
        # Softmax and apply to values
        attn_weights = F.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, v)
        
        # Reshape and project output
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.hidden_size
        )
        
        return self.out_proj(attn_output)

# ============================================================================
# 2. Multi-Query and Grouped-Query Attention
# ============================================================================

class MultiQueryAttention(nn.Module):
    """Multi-Query Attention (MQA) implementation"""
    
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        
        # Multiple query heads, single key and value head
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, self.head_dim)
        self.v_proj = nn.Linear(hidden_size, self.head_dim)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape
        
        # Project queries (multiple heads)
        q = self.q_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim)
        q = q.transpose(1, 2)  # [batch, heads, seq_len, head_dim]
        
        # Project keys and values (single head each)
        k = self.k_proj(hidden_states).unsqueeze(1)  # [batch, 1, seq_len, head_dim]
        v = self.v_proj(hidden_states).unsqueeze(1)  # [batch, 1, seq_len, head_dim]
        
        # Expand k and v to match number of query heads
        k = k.expand(-1, self.num_heads, -1, -1)
        v = v.expand(-1, self.num_heads, -1, -1)
        
        # Compute attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_weights = F.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, v)
        
        # Reshape and project
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.hidden_size
        )
        
        return self.out_proj(attn_output)

class GroupedQueryAttention(nn.Module):
    """Grouped-Query Attention (GQA) implementation"""
    
    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads
        self.kv_head_dim = hidden_size // num_kv_heads
        
        assert num_heads % num_kv_heads == 0, "num_heads must be divisible by num_kv_heads"
        self.num_queries_per_kv = num_heads // num_kv_heads
        
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape
        
        # Project queries
        q = self.q_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim)
        q = q.transpose(1, 2)
        
        # Project keys and values
        k = self.k_proj(hidden_states).view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        # Repeat k and v for each query group
        k = k.repeat_interleave(self.num_queries_per_kv, dim=1)
        v = v.repeat_interleave(self.num_queries_per_kv, dim=1)
        
        # Compute attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_weights = F.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, v)
        
        # Reshape and project
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.hidden_size
        )
        
        return self.out_proj(attn_output)

# ============================================================================
# 3. Mixture of Experts Implementation
# ============================================================================

class Expert(nn.Module):
    """Individual expert network"""
    
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.dense_1 = nn.Linear(hidden_size, intermediate_size)
        self.dense_2 = nn.Linear(intermediate_size, hidden_size)
        self.activation = nn.GELU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dense_2(self.activation(self.dense_1(x)))

class MixtureOfExperts(nn.Module):
    """Mixture of Experts layer"""
    
    def __init__(self, hidden_size: int, num_experts: int, num_experts_per_token: int = 2,
                 intermediate_size: int = None):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.num_experts_per_token = num_experts_per_token
        
        if intermediate_size is None:
            intermediate_size = 4 * hidden_size
        
        # Create experts
        self.experts = nn.ModuleList([
            Expert(hidden_size, intermediate_size) for _ in range(num_experts)
        ])
        
        # Gating network
        self.gate = nn.Linear(hidden_size, num_experts)
        
    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, hidden_size = hidden_states.shape
        
        # Flatten for easier processing
        flat_hidden = hidden_states.view(-1, hidden_size)
        
        # Compute gating scores
        gate_logits = self.gate(flat_hidden)
        gate_scores = F.softmax(gate_logits, dim=-1)
        
        # Select top-k experts per token
        top_k_scores, top_k_indices = torch.topk(gate_scores, self.num_experts_per_token, dim=-1)
        
        # Normalize top-k scores
        top_k_scores = top_k_scores / top_k_scores.sum(dim=-1, keepdim=True)
        
        # Initialize output
        output = torch.zeros_like(flat_hidden)
        
        # Process each expert
        for i in range(self.num_experts):
            # Find tokens that use this expert
            expert_mask = (top_k_indices == i).any(dim=-1)
            
            if expert_mask.any():
                # Get tokens for this expert
                expert_tokens = flat_hidden[expert_mask]
                
                # Process through expert
                expert_output = self.experts[i](expert_tokens)
                
                # Get weights for this expert
                expert_weights = top_k_scores[expert_mask]
                expert_positions = (top_k_indices[expert_mask] == i).float()
                weights = (expert_weights * expert_positions).sum(dim=-1, keepdim=True)
                
                # Add weighted output
                output[expert_mask] += expert_output * weights
        
        # Reshape back
        output = output.view(batch_size, seq_len, hidden_size)
        
        # Calculate load balancing loss
        load_balancing_loss = self._calculate_load_balancing_loss(gate_scores)
        
        return output, load_balancing_loss
    
    def _calculate_load_balancing_loss(self, gate_scores: torch.Tensor) -> torch.Tensor:
        """Calculate load balancing loss to encourage equal expert usage"""
        
        # Average gate scores across all tokens
        mean_gate_scores = gate_scores.mean(dim=0)
        
        # Calculate coefficient of variation
        cv = mean_gate_scores.std() / (mean_gate_scores.mean() + 1e-8)
        
        return cv

# ============================================================================
# 4. State Space Model (Mamba-style) Implementation
# ============================================================================

class StateSpaceModel(nn.Module):
    """Simplified State Space Model implementation"""
    
    def __init__(self, hidden_size: int, state_size: int = 16, expand_factor: int = 2):
        super().__init__()
        self.hidden_size = hidden_size
        self.state_size = state_size
        self.intermediate_size = hidden_size * expand_factor
        
        # Input projections
        self.in_proj = nn.Linear(hidden_size, self.intermediate_size * 2)
        
        # State space parameters
        self.A_log = nn.Parameter(torch.randn(self.intermediate_size, state_size))
        self.D = nn.Parameter(torch.randn(self.intermediate_size))
        
        # Selective parameters (input-dependent)
        self.x_proj = nn.Linear(self.intermediate_size, state_size)
        self.dt_proj = nn.Linear(self.intermediate_size, self.intermediate_size)
        self.B_proj = nn.Linear(self.intermediate_size, state_size)
        self.C_proj = nn.Linear(self.intermediate_size, state_size)
        
        # Output projection
        self.out_proj = nn.Linear(self.intermediate_size, hidden_size)
        
        # Activation
        self.activation = nn.SiLU()
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape
        
        # Input projection and split
        x_and_res = self.in_proj(hidden_states)
        x, res = x_and_res.split(self.intermediate_size, dim=-1)
        x = self.activation(x)
        
        # Selective parameters
        dt = F.softplus(self.dt_proj(x))  # Time step
        B = self.B_proj(x)  # Input matrix
        C = self.C_proj(x)  # Output matrix
        
        # State space computation
        A = -torch.exp(self.A_log.float())  # State matrix
        
        # Discretize continuous system
        dt_A = torch.einsum('bld,dn->bldn', dt, A)
        dt_B = torch.einsum('bld,bln->bldn', dt, B)
        
        # Compute state evolution (simplified)
        states = torch.zeros(batch_size, self.state_size, device=hidden_states.device)
        outputs = []
        
        for t in range(seq_len):
            # Update state: h_t = A * h_{t-1} + B * x_t
            states = states * torch.exp(dt_A[:, t]) + dt_B[:, t] * x[:, t].unsqueeze(-1)
            
            # Compute output: y_t = C * h_t + D * x_t
            y = torch.einsum('bn,bn->b', C[:, t], states) + self.D * x[:, t]
            outputs.append(y)
        
        # Stack outputs
        y = torch.stack(outputs, dim=1)
        
        # Apply residual connection and output projection
        y = y * self.activation(res)
        
        return self.out_proj(y)

# ============================================================================
# 5. Retrieval-Augmented Architecture
# ============================================================================

class DenseRetriever(nn.Module):
    """Dense passage retriever for RAG"""
    
    def __init__(self, encoder_model, embedding_dim: int = 768):
        super().__init__()
        self.encoder = encoder_model
        self.embedding_dim = embedding_dim
        
    def encode_query(self, query_tokens: torch.Tensor) -> torch.Tensor:
        """Encode query into dense vector"""
        outputs = self.encoder(query_tokens)
        # Use CLS token embedding
        return outputs.last_hidden_state[:, 0]
    
    def encode_passage(self, passage_tokens: torch.Tensor) -> torch.Tensor:
        """Encode passage into dense vector"""
        outputs = self.encoder(passage_tokens)
        # Use CLS token embedding
        return outputs.last_hidden_state[:, 0]

class RAGModel(nn.Module):
    """Retrieval-Augmented Generation model"""
    
    def __init__(self, retriever: DenseRetriever, generator, knowledge_base, 
                 top_k: int = 5):
        super().__init__()
        self.retriever = retriever
        self.generator = generator
        self.knowledge_base = knowledge_base  # External knowledge base
        self.top_k = top_k
    
    def retrieve(self, query_tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Retrieve relevant passages"""
        
        # Encode query
        query_embedding = self.retriever.encode_query(query_tokens)
        
        # Search knowledge base (simplified - in practice use FAISS)
        similarities = torch.matmul(query_embedding, self.knowledge_base.T)
        top_k_scores, top_k_indices = torch.topk(similarities, self.top_k, dim=-1)
        
        # Get retrieved passages
        retrieved_passages = self.knowledge_base[top_k_indices]
        
        return retrieved_passages, top_k_scores
    
    def forward(self, query_tokens: torch.Tensor, 
                target_tokens: Optional[torch.Tensor] = None) -> torch.Tensor:
        
        # Retrieve relevant passages
        retrieved_passages, retrieval_scores = self.retrieve(query_tokens)
        
        # Concatenate query with retrieved passages
        batch_size = query_tokens.size(0)
        
        # For each item in batch, concatenate with top-k passages
        augmented_inputs = []
        for i in range(batch_size):
            # Combine query with retrieved passages
            combined_input = torch.cat([
                query_tokens[i],
                retrieved_passages[i].flatten()
            ], dim=0)
            augmented_inputs.append(combined_input)
        
        # Pad to same length
        max_len = max(inp.size(0) for inp in augmented_inputs)
        padded_inputs = torch.stack([
            F.pad(inp, (0, max_len - inp.size(0))) for inp in augmented_inputs
        ])
        
        # Generate response
        if target_tokens is not None:
            # Training mode
            outputs = self.generator(padded_inputs, labels=target_tokens)
            return outputs
        else:
            # Inference mode
            outputs = self.generator.generate(padded_inputs)
            return outputs

# ============================================================================
# 6. Hierarchical Attention Implementation
# ============================================================================

class HierarchicalAttention(nn.Module):
    """Multi-level hierarchical attention"""
    
    def __init__(self, hidden_size: int, num_heads: int, num_levels: int = 3):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_levels = num_levels
        
        # Attention layers for each level
        self.attention_layers = nn.ModuleList([
            nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
            for _ in range(num_levels)
        ])
        
        # Pooling layers to aggregate information across levels
        self.pooling_layers = nn.ModuleList([
            nn.AdaptiveAvgPool1d(1) for _ in range(num_levels - 1)
        ])
        
        # Layer normalization
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_size) for _ in range(num_levels)
        ])
    
    def forward(self, hidden_states: torch.Tensor, 
                level_boundaries: List[List[int]]) -> torch.Tensor:
        """
        Args:
            hidden_states: [batch_size, seq_len, hidden_size]
            level_boundaries: List of boundaries for each hierarchical level
        """
        
        batch_size, seq_len, hidden_size = hidden_states.shape
        current_states = hidden_states
        
        # Process each hierarchical level
        for level in range(self.num_levels):
            # Apply attention at current level
            attn_output, _ = self.attention_layers[level](
                current_states, current_states, current_states
            )
            
            # Add residual connection and layer norm
            current_states = self.layer_norms[level](current_states + attn_output)
            
            # Pool for next level (except last level)
            if level < self.num_levels - 1:
                # Aggregate within level boundaries
                pooled_states = []
                
                for batch_idx in range(batch_size):
                    boundaries = level_boundaries[batch_idx]
                    level_representations = []
                    
                    for start, end in zip(boundaries[:-1], boundaries[1:]):
                        # Pool representations within boundary
                        segment = current_states[batch_idx, start:end]
                        pooled = segment.mean(dim=0, keepdim=True)
                        level_representations.append(pooled)
                    
                    pooled_states.append(torch.cat(level_representations, dim=0))
                
                # Pad to same length
                max_segments = max(state.size(0) for state in pooled_states)
                padded_states = []
                
                for state in pooled_states:
                    if state.size(0) < max_segments:
                        padding = torch.zeros(
                            max_segments - state.size(0), hidden_size,
                            device=state.device, dtype=state.dtype
                        )
                        state = torch.cat([state, padding], dim=0)
                    padded_states.append(state)
                
                current_states = torch.stack(padded_states, dim=0)
        
        return current_states

# ============================================================================
# 7. Efficient Mobile Architecture
# ============================================================================

class InvertedBottleneck(nn.Module):
    """Inverted bottleneck block for mobile architectures"""
    
    def __init__(self, hidden_size: int, bottleneck_size: int, expand_ratio: int = 6):
        super().__init__()
        expanded_size = bottleneck_size * expand_ratio
        
        self.expand = nn.Linear(hidden_size, expanded_size)
        self.depthwise = nn.Linear(expanded_size, expanded_size)
        self.project = nn.Linear(expanded_size, hidden_size)
        
        self.activation = nn.ReLU6()
        self.use_residual = True
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        
        # Expand
        x = self.activation(self.expand(x))
        
        # Depthwise
        x = self.activation(self.depthwise(x))
        
        # Project back
        x = self.project(x)
        
        # Residual connection
        if self.use_residual:
            x = x + identity
        
        return x

class MobileBERT(nn.Module):
    """Mobile-optimized BERT architecture"""
    
    def __init__(self, vocab_size: int, hidden_size: int = 512, num_layers: int = 24,
                 num_heads: int = 4, bottleneck_size: int = 128):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Embeddings
        self.embeddings = nn.Embedding(vocab_size, hidden_size)
        self.position_embeddings = nn.Embedding(512, hidden_size)
        
        # Transformer layers with bottlenecks
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                'attention': nn.MultiheadAttention(
                    bottleneck_size, num_heads, batch_first=True
                ),
                'bottleneck_input': nn.Linear(hidden_size, bottleneck_size),
                'bottleneck_output': nn.Linear(bottleneck_size, hidden_size),
                'ffn': InvertedBottleneck(hidden_size, bottleneck_size),
                'layer_norm_1': nn.LayerNorm(bottleneck_size),
                'layer_norm_2': nn.LayerNorm(hidden_size)
            })
            for _ in range(num_layers)
        ])
        
        # Output
        self.pooler = nn.Linear(hidden_size, hidden_size)
    
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = input_ids.shape
        
        # Embeddings
        token_embeddings = self.embeddings(input_ids)
        position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        position_embeddings = self.position_embeddings(position_ids)
        
        hidden_states = token_embeddings + position_embeddings
        
        # Transformer layers
        for layer in self.layers:
            # Bottleneck for attention
            bottleneck_states = layer['bottleneck_input'](hidden_states)
            
            # Self-attention
            attn_output, _ = layer['attention'](
                bottleneck_states, bottleneck_states, bottleneck_states
            )
            bottleneck_states = layer['layer_norm_1'](bottleneck_states + attn_output)
            
            # Project back to full size
            hidden_states = layer['bottleneck_output'](bottleneck_states)
            
            # Feed-forward with residual
            ffn_output = layer['ffn'](hidden_states)
            hidden_states = layer['layer_norm_2'](hidden_states + ffn_output)
        
        # Pooling
        pooled_output = self.pooler(hidden_states[:, 0])  # CLS token
        
        return pooled_output

# ============================================================================
# 8. Example Usage and Testing
# ============================================================================

def test_architectures():
    """Test different architecture implementations"""
    
    batch_size, seq_len, hidden_size = 2, 512, 768
    
    # Test sparse attention
    print("Testing Sparse Attention...")
    sparse_attn = SparseAttention(hidden_size, num_heads=12)
    x = torch.randn(batch_size, seq_len, hidden_size)
    output = sparse_attn(x)
    print(f"Sparse Attention Output Shape: {output.shape}")
    
    # Test MQA
    print("Testing Multi-Query Attention...")
    mqa = MultiQueryAttention(hidden_size, num_heads=12)
    output = mqa(x)
    print(f"MQA Output Shape: {output.shape}")
    
    # Test GQA
    print("Testing Grouped-Query Attention...")
    gqa = GroupedQueryAttention(hidden_size, num_heads=12, num_kv_heads=4)
    output = gqa(x)
    print(f"GQA Output Shape: {output.shape}")
    
    # Test MoE
    print("Testing Mixture of Experts...")
    moe = MixtureOfExperts(hidden_size, num_experts=8)
    output, load_loss = moe(x)
    print(f"MoE Output Shape: {output.shape}, Load Loss: {load_loss.item():.4f}")
    
    # Test State Space Model
    print("Testing State Space Model...")
    ssm = StateSpaceModel(hidden_size)
    output = ssm(x)
    print(f"SSM Output Shape: {output.shape}")
    
    print("All architecture tests completed successfully!")

if __name__ == "__main__":
    test_architectures()
