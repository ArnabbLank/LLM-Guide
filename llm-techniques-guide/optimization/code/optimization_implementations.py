"""
Optimization Techniques - Code Implementations
"""

import torch
import torch.nn as nn
import torch.quantization as quant
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
import time
import psutil
from dataclasses import dataclass
from collections import defaultdict

# ============================================================================
# 1. Model Quantization Implementation
# ============================================================================

class ModelQuantizer:
    def __init__(self, model: nn.Module):
        self.model = model
        self.calibration_data = []
    
    def post_training_quantization(self, calibration_loader, backend='fbgemm'):
        """Apply post-training quantization"""
        
        # Set quantization config
        self.model.qconfig = torch.quantization.get_default_qconfig(backend)
        
        # Prepare model for quantization
        prepared_model = torch.quantization.prepare(self.model, inplace=False)
        
        # Calibrate with sample data
        prepared_model.eval()
        with torch.no_grad():
            for batch in calibration_loader:
                prepared_model(batch)
        
        # Convert to quantized model
        quantized_model = torch.quantization.convert(prepared_model, inplace=False)
        
        return quantized_model
    
    def quantization_aware_training(self, train_loader, optimizer, epochs=3):
        """Apply quantization-aware training"""
        
        # Set QAT config
        self.model.qconfig = torch.quantization.get_default_qat_qconfig('fbgemm')
        
        # Prepare for QAT
        prepared_model = torch.quantization.prepare_qat(self.model, inplace=False)
        
        # Training loop
        prepared_model.train()
        for epoch in range(epochs):
            for batch_idx, (data, target) in enumerate(train_loader):
                optimizer.zero_grad()
                output = prepared_model(data)
                loss = nn.CrossEntropyLoss()(output, target)
                loss.backward()
                optimizer.step()
        
        # Convert to quantized model
        prepared_model.eval()
        quantized_model = torch.quantization.convert(prepared_model, inplace=False)
        
        return quantized_model
    
    def dynamic_quantization(self, dtype=torch.qint8):
        """Apply dynamic quantization"""
        
        quantized_model = torch.quantization.quantize_dynamic(
            self.model,
            {nn.Linear, nn.Conv2d},
            dtype=dtype
        )
        
        return quantized_model

# ============================================================================
# 2. Model Pruning Implementation
# ============================================================================

import torch.nn.utils.prune as prune

class ModelPruner:
    def __init__(self, model: nn.Module):
        self.model = model
        self.pruned_modules = []
    
    def magnitude_pruning(self, amount: float = 0.5, structured: bool = False):
        """Apply magnitude-based pruning"""
        
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                if structured:
                    # Structured pruning (remove entire channels/neurons)
                    prune.ln_structured(
                        module, name='weight', amount=amount, n=2, dim=0
                    )
                else:
                    # Unstructured pruning (remove individual weights)
                    prune.l1_unstructured(module, name='weight', amount=amount)
                
                self.pruned_modules.append((module, 'weight'))
        
        return self.model
    
    def gradual_pruning(self, train_loader, optimizer, target_sparsity: float = 0.8, 
                       epochs: int = 10):
        """Apply gradual pruning during training"""
        
        # Calculate pruning schedule
        initial_sparsity = 0.0
        sparsity_increment = (target_sparsity - initial_sparsity) / epochs
        
        for epoch in range(epochs):
            current_sparsity = initial_sparsity + epoch * sparsity_increment
            
            # Apply pruning for this epoch
            self.magnitude_pruning(amount=current_sparsity)
            
            # Train for one epoch
            self.model.train()
            for batch_idx, (data, target) in enumerate(train_loader):
                optimizer.zero_grad()
                output = self.model(data)
                loss = nn.CrossEntropyLoss()(output, target)
                loss.backward()
                optimizer.step()
        
        return self.model
    
    def remove_pruning_masks(self):
        """Permanently remove pruned weights"""
        
        for module, param_name in self.pruned_modules:
            prune.remove(module, param_name)
        
        return self.model
    
    def get_sparsity_stats(self) -> Dict[str, float]:
        """Calculate sparsity statistics"""
        
        stats = {}
        total_params = 0
        total_zero_params = 0
        
        for name, module in self.model.named_modules():
            if hasattr(module, 'weight'):
                weight = module.weight
                module_params = weight.numel()
                module_zero_params = (weight == 0).sum().item()
                
                total_params += module_params
                total_zero_params += module_zero_params
                
                stats[name] = {
                    'sparsity': module_zero_params / module_params,
                    'params': module_params,
                    'zero_params': module_zero_params
                }
        
        stats['overall'] = {
            'sparsity': total_zero_params / total_params,
            'total_params': total_params,
            'total_zero_params': total_zero_params
        }
        
        return stats

# ============================================================================
# 3. Knowledge Distillation Implementation
# ============================================================================

class KnowledgeDistiller:
    def __init__(self, teacher_model: nn.Module, student_model: nn.Module, 
                 temperature: float = 4.0, alpha: float = 0.7):
        self.teacher = teacher_model
        self.student = student_model
        self.temperature = temperature
        self.alpha = alpha
        
        # Freeze teacher model
        for param in self.teacher.parameters():
            param.requires_grad = False
        self.teacher.eval()
    
    def distillation_loss(self, student_logits, teacher_logits, labels):
        """Compute combined distillation loss"""
        
        # Soft targets from teacher
        soft_targets = torch.softmax(teacher_logits / self.temperature, dim=1)
        soft_student = torch.log_softmax(student_logits / self.temperature, dim=1)
        
        # Distillation loss (KL divergence)
        distill_loss = nn.KLDivLoss(reduction='batchmean')(soft_student, soft_targets)
        distill_loss *= (self.temperature ** 2)
        
        # Hard targets loss
        hard_loss = nn.CrossEntropyLoss()(student_logits, labels)
        
        # Combined loss
        total_loss = self.alpha * distill_loss + (1 - self.alpha) * hard_loss
        
        return total_loss, distill_loss, hard_loss
    
    def train_student(self, train_loader, optimizer, epochs: int = 10):
        """Train student model with knowledge distillation"""
        
        self.student.train()
        
        for epoch in range(epochs):
            total_loss = 0
            total_distill_loss = 0
            total_hard_loss = 0
            
            for batch_idx, (data, target) in enumerate(train_loader):
                optimizer.zero_grad()
                
                # Get teacher predictions
                with torch.no_grad():
                    teacher_logits = self.teacher(data)
                
                # Get student predictions
                student_logits = self.student(data)
                
                # Compute loss
                loss, distill_loss, hard_loss = self.distillation_loss(
                    student_logits, teacher_logits, target
                )
                
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                total_distill_loss += distill_loss.item()
                total_hard_loss += hard_loss.item()
            
            print(f"Epoch {epoch+1}/{epochs}")
            print(f"  Total Loss: {total_loss/len(train_loader):.4f}")
            print(f"  Distill Loss: {total_distill_loss/len(train_loader):.4f}")
            print(f"  Hard Loss: {total_hard_loss/len(train_loader):.4f}")
        
        return self.student

# ============================================================================
# 4. Inference Optimization Implementation
# ============================================================================

class InferenceOptimizer:
    def __init__(self, model: nn.Module):
        self.model = model
        self.kv_cache = {}
        self.batch_queue = []
    
    def enable_kv_caching(self):
        """Enable key-value caching for transformer models"""
        
        def forward_with_cache(self, hidden_states, past_key_value=None):
            # Compute query, key, value
            query = self.q_proj(hidden_states)
            key = self.k_proj(hidden_states)
            value = self.v_proj(hidden_states)
            
            if past_key_value is not None:
                # Concatenate with cached key-value
                past_key, past_value = past_key_value
                key = torch.cat([past_key, key], dim=-2)
                value = torch.cat([past_value, value], dim=-2)
            
            # Store current key-value for next iteration
            present_key_value = (key, value)
            
            # Compute attention
            attention_output = self.attention(query, key, value)
            
            return attention_output, present_key_value
        
        # Replace forward methods in attention layers
        for module in self.model.modules():
            if hasattr(module, 'self_attn'):
                module.self_attn.forward = forward_with_cache.__get__(
                    module.self_attn, module.self_attn.__class__
                )
    
    def dynamic_batching(self, max_batch_size: int = 8, max_wait_time: float = 0.1):
        """Implement dynamic batching for inference"""
        
        class DynamicBatcher:
            def __init__(self, model, max_batch_size, max_wait_time):
                self.model = model
                self.max_batch_size = max_batch_size
                self.max_wait_time = max_wait_time
                self.batch_queue = []
                self.last_batch_time = time.time()
            
            def add_request(self, input_data, callback):
                self.batch_queue.append((input_data, callback))
                
                # Process batch if conditions are met
                if (len(self.batch_queue) >= self.max_batch_size or 
                    time.time() - self.last_batch_time > self.max_wait_time):
                    self.process_batch()
            
            def process_batch(self):
                if not self.batch_queue:
                    return
                
                # Prepare batch
                inputs = [item[0] for item in self.batch_queue]
                callbacks = [item[1] for item in self.batch_queue]
                
                # Pad sequences to same length
                max_len = max(len(inp) for inp in inputs)
                padded_inputs = []
                
                for inp in inputs:
                    padded = inp + [0] * (max_len - len(inp))
                    padded_inputs.append(padded)
                
                batch_tensor = torch.tensor(padded_inputs)
                
                # Run inference
                with torch.no_grad():
                    outputs = self.model(batch_tensor)
                
                # Return results to callbacks
                for i, callback in enumerate(callbacks):
                    callback(outputs[i])
                
                # Clear batch
                self.batch_queue.clear()
                self.last_batch_time = time.time()
        
        return DynamicBatcher(self.model, max_batch_size, max_wait_time)
    
    def mixed_precision_inference(self):
        """Enable mixed precision inference"""
        
        # Convert model to half precision
        self.model = self.model.half()
        
        def forward_with_amp(self, *args, **kwargs):
            with torch.cuda.amp.autocast():
                return self.original_forward(*args, **kwargs)
        
        # Store original forward and replace with AMP version
        self.model.original_forward = self.model.forward
        self.model.forward = forward_with_amp.__get__(self.model, self.model.__class__)
        
        return self.model

# ============================================================================
# 5. Memory Optimization Implementation
# ============================================================================

class MemoryOptimizer:
    def __init__(self, model: nn.Module):
        self.model = model
    
    def enable_gradient_checkpointing(self):
        """Enable gradient checkpointing to trade compute for memory"""
        
        def checkpoint_forward(self, *args):
            return torch.utils.checkpoint.checkpoint(
                self.original_forward, *args, use_reentrant=False
            )
        
        # Apply to transformer blocks
        for module in self.model.modules():
            if hasattr(module, 'forward') and 'block' in module.__class__.__name__.lower():
                module.original_forward = module.forward
                module.forward = checkpoint_forward.__get__(module, module.__class__)
        
        return self.model
    
    def setup_zero_optimization(self, stage: int = 2):
        """Setup ZeRO optimization for distributed training"""
        
        zero_config = {
            "stage": stage,
            "partition_gradients": stage >= 2,
            "partition_parameters": stage >= 3,
            "contiguous_gradients": True,
            "overlap_comm": True,
            "allgather_bucket_size": 5e8,
            "reduce_bucket_size": 5e8
        }
        
        if stage >= 3:
            zero_config.update({
                "stage3_max_live_parameters": 1e9,
                "stage3_max_reuse_distance": 1e9,
                "stage3_prefetch_bucket_size": 5e7,
                "stage3_param_persistence_threshold": 1e5
            })
        
        return zero_config
    
    def cpu_offloading(self, offload_optimizer: bool = True, offload_params: bool = False):
        """Setup CPU offloading configuration"""
        
        offload_config = {}
        
        if offload_optimizer:
            offload_config["optimizer"] = {
                "device": "cpu",
                "pin_memory": True,
                "buffer_count": 4,
                "fast_init": False
            }
        
        if offload_params:
            offload_config["parameter"] = {
                "device": "cpu",
                "pin_memory": True,
                "buffer_count": 5,
                "buffer_size": 1e8,
                "max_in_cpu": 1e9
            }
        
        return offload_config

# ============================================================================
# 6. Performance Profiler
# ============================================================================

@dataclass
class PerformanceMetrics:
    inference_time: float
    memory_usage: float
    throughput: float
    model_size: float
    accuracy: float = None

class PerformanceProfiler:
    def __init__(self):
        self.metrics_history = []
    
    def profile_model(self, model: nn.Module, test_loader, device='cuda') -> PerformanceMetrics:
        """Profile model performance"""
        
        model.eval()
        model = model.to(device)
        
        # Measure inference time
        inference_times = []
        correct_predictions = 0
        total_predictions = 0
        
        torch.cuda.empty_cache()
        start_memory = torch.cuda.memory_allocated() if device == 'cuda' else 0
        
        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(test_loader):
                data, target = data.to(device), target.to(device)
                
                start_time = time.time()
                output = model(data)
                torch.cuda.synchronize() if device == 'cuda' else None
                end_time = time.time()
                
                inference_times.append(end_time - start_time)
                
                # Calculate accuracy
                pred = output.argmax(dim=1)
                correct_predictions += pred.eq(target).sum().item()
                total_predictions += target.size(0)
                
                if batch_idx >= 100:  # Limit profiling to 100 batches
                    break
        
        # Calculate metrics
        avg_inference_time = np.mean(inference_times)
        peak_memory = torch.cuda.max_memory_allocated() if device == 'cuda' else psutil.virtual_memory().used
        memory_usage = (peak_memory - start_memory) / 1024**3  # GB
        throughput = len(test_loader.dataset) / sum(inference_times)
        model_size = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024**2  # MB
        accuracy = correct_predictions / total_predictions if total_predictions > 0 else None
        
        metrics = PerformanceMetrics(
            inference_time=avg_inference_time,
            memory_usage=memory_usage,
            throughput=throughput,
            model_size=model_size,
            accuracy=accuracy
        )
        
        self.metrics_history.append(metrics)
        return metrics
    
    def compare_models(self, models: Dict[str, nn.Module], test_loader) -> Dict[str, PerformanceMetrics]:
        """Compare performance of multiple models"""
        
        results = {}
        
        for name, model in models.items():
            print(f"Profiling {name}...")
            metrics = self.profile_model(model, test_loader)
            results[name] = metrics
            
            print(f"  Inference Time: {metrics.inference_time:.4f}s")
            print(f"  Memory Usage: {metrics.memory_usage:.2f}GB")
            print(f"  Throughput: {metrics.throughput:.1f} samples/s")
            print(f"  Model Size: {metrics.model_size:.1f}MB")
            if metrics.accuracy:
                print(f"  Accuracy: {metrics.accuracy:.3f}")
            print()
        
        return results

# ============================================================================
# 7. Optimization Pipeline
# ============================================================================

class OptimizationPipeline:
    def __init__(self, model: nn.Module):
        self.original_model = model
        self.current_model = model
        self.optimization_history = []
    
    def apply_quantization(self, method='dynamic', **kwargs):
        """Apply quantization optimization"""
        
        quantizer = ModelQuantizer(self.current_model)
        
        if method == 'dynamic':
            self.current_model = quantizer.dynamic_quantization(**kwargs)
        elif method == 'static':
            self.current_model = quantizer.post_training_quantization(**kwargs)
        elif method == 'qat':
            self.current_model = quantizer.quantization_aware_training(**kwargs)
        
        self.optimization_history.append(f"Applied {method} quantization")
        return self
    
    def apply_pruning(self, method='magnitude', **kwargs):
        """Apply pruning optimization"""
        
        pruner = ModelPruner(self.current_model)
        
        if method == 'magnitude':
            self.current_model = pruner.magnitude_pruning(**kwargs)
        elif method == 'gradual':
            self.current_model = pruner.gradual_pruning(**kwargs)
        
        pruner.remove_pruning_masks()
        self.optimization_history.append(f"Applied {method} pruning")
        return self
    
    def apply_distillation(self, student_model: nn.Module, **kwargs):
        """Apply knowledge distillation"""
        
        distiller = KnowledgeDistiller(self.current_model, student_model, **kwargs)
        self.current_model = distiller.train_student(**kwargs)
        
        self.optimization_history.append("Applied knowledge distillation")
        return self
    
    def optimize_inference(self, enable_amp=True, enable_caching=True, **kwargs):
        """Apply inference optimizations"""
        
        optimizer = InferenceOptimizer(self.current_model)
        
        if enable_amp:
            self.current_model = optimizer.mixed_precision_inference()
        
        if enable_caching:
            optimizer.enable_kv_caching()
        
        self.optimization_history.append("Applied inference optimizations")
        return self
    
    def get_optimized_model(self):
        """Get the final optimized model"""
        return self.current_model
    
    def get_optimization_summary(self):
        """Get summary of applied optimizations"""
        return {
            'optimizations': self.optimization_history,
            'total_steps': len(self.optimization_history)
        }

# ============================================================================
# 8. Example Usage
# ============================================================================

def main():
    """Example usage of optimization techniques"""
    
    # Create a simple model for demonstration
    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Linear(784, 256),
                nn.ReLU(),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Linear(128, 10)
            )
        
        def forward(self, x):
            return self.layers(x)
    
    model = SimpleModel()
    
    # Example 1: Quantization
    print("=== Quantization Example ===")
    quantizer = ModelQuantizer(model)
    quantized_model = quantizer.dynamic_quantization()
    
    # Example 2: Pruning
    print("=== Pruning Example ===")
    pruner = ModelPruner(model)
    pruned_model = pruner.magnitude_pruning(amount=0.5)
    sparsity_stats = pruner.get_sparsity_stats()
    print(f"Overall sparsity: {sparsity_stats['overall']['sparsity']:.2%}")
    
    # Example 3: Optimization Pipeline
    print("=== Optimization Pipeline Example ===")
    pipeline = OptimizationPipeline(model)
    
    optimized_model = (pipeline
                      .apply_quantization(method='dynamic')
                      .apply_pruning(method='magnitude', amount=0.3)
                      .optimize_inference(enable_amp=True)
                      .get_optimized_model())
    
    summary = pipeline.get_optimization_summary()
    print(f"Applied optimizations: {summary['optimizations']}")

if __name__ == "__main__":
    main()
