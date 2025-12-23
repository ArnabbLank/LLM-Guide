"""
Deployment Strategies - Code Implementations
"""

import asyncio
import time
import logging
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from enum import Enum
import json
import threading
from concurrent.futures import ThreadPoolExecutor
import queue
import psutil
import torch

# ============================================================================
# 1. Load Balancer Implementation
# ============================================================================

class LoadBalancingStrategy(Enum):
    ROUND_ROBIN = "round_robin"
    LEAST_CONNECTIONS = "least_connections"
    WEIGHTED_ROUND_ROBIN = "weighted_round_robin"
    LEAST_RESPONSE_TIME = "least_response_time"

@dataclass
class ServerInstance:
    id: str
    host: str
    port: int
    weight: float = 1.0
    active_connections: int = 0
    total_requests: int = 0
    total_response_time: float = 0.0
    is_healthy: bool = True
    last_health_check: float = field(default_factory=time.time)

class LoadBalancer:
    def __init__(self, strategy: LoadBalancingStrategy = LoadBalancingStrategy.ROUND_ROBIN):
        self.strategy = strategy
        self.servers: List[ServerInstance] = []
        self.current_index = 0
        self.lock = threading.Lock()
    
    def add_server(self, server: ServerInstance):
        """Add a server to the load balancer"""
        with self.lock:
            self.servers.append(server)
    
    def remove_server(self, server_id: str):
        """Remove a server from the load balancer"""
        with self.lock:
            self.servers = [s for s in self.servers if s.id != server_id]
    
    def get_next_server(self) -> Optional[ServerInstance]:
        """Get the next server based on the load balancing strategy"""
        
        healthy_servers = [s for s in self.servers if s.is_healthy]
        if not healthy_servers:
            return None
        
        if self.strategy == LoadBalancingStrategy.ROUND_ROBIN:
            return self._round_robin(healthy_servers)
        elif self.strategy == LoadBalancingStrategy.LEAST_CONNECTIONS:
            return self._least_connections(healthy_servers)
        elif self.strategy == LoadBalancingStrategy.WEIGHTED_ROUND_ROBIN:
            return self._weighted_round_robin(healthy_servers)
        elif self.strategy == LoadBalancingStrategy.LEAST_RESPONSE_TIME:
            return self._least_response_time(healthy_servers)
        
        return healthy_servers[0]  # Fallback
    
    def _round_robin(self, servers: List[ServerInstance]) -> ServerInstance:
        """Round robin load balancing"""
        with self.lock:
            server = servers[self.current_index % len(servers)]
            self.current_index += 1
            return server
    
    def _least_connections(self, servers: List[ServerInstance]) -> ServerInstance:
        """Least connections load balancing"""
        return min(servers, key=lambda s: s.active_connections)
    
    def _weighted_round_robin(self, servers: List[ServerInstance]) -> ServerInstance:
        """Weighted round robin load balancing"""
        total_weight = sum(s.weight for s in servers)
        
        with self.lock:
            target_weight = (self.current_index % total_weight)
            current_weight = 0
            
            for server in servers:
                current_weight += server.weight
                if current_weight > target_weight:
                    self.current_index += 1
                    return server
            
            return servers[0]  # Fallback
    
    def _least_response_time(self, servers: List[ServerInstance]) -> ServerInstance:
        """Least response time load balancing"""
        def avg_response_time(server):
            if server.total_requests == 0:
                return 0
            return server.total_response_time / server.total_requests
        
        return min(servers, key=avg_response_time)
    
    def update_server_stats(self, server_id: str, response_time: float, success: bool):
        """Update server statistics after a request"""
        with self.lock:
            for server in self.servers:
                if server.id == server_id:
                    server.total_requests += 1
                    if success:
                        server.total_response_time += response_time
                    break

# ============================================================================
# 2. Auto-scaling Implementation
# ============================================================================

@dataclass
class ScalingMetrics:
    cpu_utilization: float
    memory_utilization: float
    gpu_utilization: float
    request_rate: float
    response_time: float
    queue_length: int

class AutoScaler:
    def __init__(self, min_replicas: int = 1, max_replicas: int = 10, 
                 target_cpu: float = 70.0, target_memory: float = 80.0):
        self.min_replicas = min_replicas
        self.max_replicas = max_replicas
        self.target_cpu = target_cpu
        self.target_memory = target_memory
        self.current_replicas = min_replicas
        self.metrics_history: List[ScalingMetrics] = []
        self.last_scale_time = time.time()
        self.scale_cooldown = 300  # 5 minutes
    
    def collect_metrics(self) -> ScalingMetrics:
        """Collect current system metrics"""
        
        # Get CPU and memory usage
        cpu_percent = psutil.cpu_percent(interval=1)
        memory_percent = psutil.virtual_memory().percent
        
        # Mock GPU utilization (in practice, use nvidia-ml-py)
        gpu_percent = 0.0
        if torch.cuda.is_available():
            gpu_percent = torch.cuda.utilization()
        
        # Mock request metrics (in practice, get from monitoring system)
        request_rate = 100.0  # requests per second
        response_time = 0.5   # seconds
        queue_length = 0      # pending requests
        
        return ScalingMetrics(
            cpu_utilization=cpu_percent,
            memory_utilization=memory_percent,
            gpu_utilization=gpu_percent,
            request_rate=request_rate,
            response_time=response_time,
            queue_length=queue_length
        )
    
    def should_scale_up(self, metrics: ScalingMetrics) -> bool:
        """Determine if we should scale up"""
        
        if self.current_replicas >= self.max_replicas:
            return False
        
        # Check if cooldown period has passed
        if time.time() - self.last_scale_time < self.scale_cooldown:
            return False
        
        # Scale up conditions
        conditions = [
            metrics.cpu_utilization > self.target_cpu,
            metrics.memory_utilization > self.target_memory,
            metrics.gpu_utilization > 85.0,
            metrics.response_time > 2.0,
            metrics.queue_length > 10
        ]
        
        # Scale up if any condition is met
        return any(conditions)
    
    def should_scale_down(self, metrics: ScalingMetrics) -> bool:
        """Determine if we should scale down"""
        
        if self.current_replicas <= self.min_replicas:
            return False
        
        # Check if cooldown period has passed
        if time.time() - self.last_scale_time < self.scale_cooldown:
            return False
        
        # Scale down conditions (all must be met)
        conditions = [
            metrics.cpu_utilization < self.target_cpu * 0.5,
            metrics.memory_utilization < self.target_memory * 0.5,
            metrics.gpu_utilization < 40.0,
            metrics.response_time < 1.0,
            metrics.queue_length == 0
        ]
        
        return all(conditions)
    
    def calculate_desired_replicas(self, metrics: ScalingMetrics) -> int:
        """Calculate desired number of replicas based on metrics"""
        
        # CPU-based scaling
        cpu_replicas = max(1, int(self.current_replicas * metrics.cpu_utilization / self.target_cpu))
        
        # Memory-based scaling
        memory_replicas = max(1, int(self.current_replicas * metrics.memory_utilization / self.target_memory))
        
        # Take the maximum of both
        desired_replicas = max(cpu_replicas, memory_replicas)
        
        # Clamp to min/max bounds
        return max(self.min_replicas, min(self.max_replicas, desired_replicas))
    
    def scale(self, target_replicas: int) -> bool:
        """Scale to target number of replicas"""
        
        if target_replicas == self.current_replicas:
            return False
        
        print(f"Scaling from {self.current_replicas} to {target_replicas} replicas")
        
        # In practice, this would call Kubernetes API or cloud provider API
        self.current_replicas = target_replicas
        self.last_scale_time = time.time()
        
        return True
    
    def run_scaling_loop(self):
        """Main auto-scaling loop"""
        
        while True:
            try:
                # Collect metrics
                metrics = self.collect_metrics()
                self.metrics_history.append(metrics)
                
                # Keep only last 100 metrics
                if len(self.metrics_history) > 100:
                    self.metrics_history.pop(0)
                
                # Make scaling decision
                if self.should_scale_up(metrics):
                    new_replicas = min(self.max_replicas, self.current_replicas + 1)
                    self.scale(new_replicas)
                elif self.should_scale_down(metrics):
                    new_replicas = max(self.min_replicas, self.current_replicas - 1)
                    self.scale(new_replicas)
                
                # Wait before next check
                time.sleep(30)  # Check every 30 seconds
                
            except Exception as e:
                print(f"Error in scaling loop: {e}")
                time.sleep(60)  # Wait longer on error

# ============================================================================
# 3. Circuit Breaker Implementation
# ============================================================================

class CircuitBreakerState(Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"

class CircuitBreaker:
    def __init__(self, failure_threshold: int = 5, recovery_timeout: int = 60,
                 expected_exception: type = Exception):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.expected_exception = expected_exception
        
        self.failure_count = 0
        self.last_failure_time = None
        self.state = CircuitBreakerState.CLOSED
        self.lock = threading.Lock()
    
    def __call__(self, func: Callable) -> Callable:
        """Decorator to wrap functions with circuit breaker"""
        
        def wrapper(*args, **kwargs):
            with self.lock:
                if self.state == CircuitBreakerState.OPEN:
                    if self._should_attempt_reset():
                        self.state = CircuitBreakerState.HALF_OPEN
                    else:
                        raise Exception("Circuit breaker is OPEN")
                
                try:
                    result = func(*args, **kwargs)
                    self._on_success()
                    return result
                    
                except self.expected_exception as e:
                    self._on_failure()
                    raise e
        
        return wrapper
    
    def _should_attempt_reset(self) -> bool:
        """Check if we should attempt to reset the circuit breaker"""
        return (self.last_failure_time and 
                time.time() - self.last_failure_time >= self.recovery_timeout)
    
    def _on_success(self):
        """Handle successful request"""
        self.failure_count = 0
        self.state = CircuitBreakerState.CLOSED
    
    def _on_failure(self):
        """Handle failed request"""
        self.failure_count += 1
        self.last_failure_time = time.time()
        
        if self.failure_count >= self.failure_threshold:
            self.state = CircuitBreakerState.OPEN

# ============================================================================
# 4. Health Check Implementation
# ============================================================================

class HealthChecker:
    def __init__(self, check_interval: int = 30):
        self.check_interval = check_interval
        self.health_checks: Dict[str, Callable] = {}
        self.health_status: Dict[str, bool] = {}
        self.running = False
    
    def register_check(self, name: str, check_func: Callable):
        """Register a health check function"""
        self.health_checks[name] = check_func
        self.health_status[name] = True
    
    def run_check(self, name: str) -> bool:
        """Run a specific health check"""
        try:
            check_func = self.health_checks[name]
            result = check_func()
            self.health_status[name] = bool(result)
            return self.health_status[name]
        except Exception as e:
            print(f"Health check {name} failed: {e}")
            self.health_status[name] = False
            return False
    
    def run_all_checks(self) -> Dict[str, bool]:
        """Run all registered health checks"""
        for name in self.health_checks:
            self.run_check(name)
        return self.health_status.copy()
    
    def is_healthy(self) -> bool:
        """Check if all health checks are passing"""
        return all(self.health_status.values())
    
    def start_monitoring(self):
        """Start continuous health monitoring"""
        self.running = True
        
        def monitor_loop():
            while self.running:
                self.run_all_checks()
                time.sleep(self.check_interval)
        
        thread = threading.Thread(target=monitor_loop, daemon=True)
        thread.start()
    
    def stop_monitoring(self):
        """Stop health monitoring"""
        self.running = False

# Example health check functions
def check_model_loaded() -> bool:
    """Check if ML model is loaded and ready"""
    # In practice, check if model is loaded in memory
    return True

def check_gpu_available() -> bool:
    """Check if GPU is available and responsive"""
    if torch.cuda.is_available():
        try:
            # Simple GPU operation to test responsiveness
            x = torch.randn(100, 100).cuda()
            y = torch.matmul(x, x)
            return True
        except Exception:
            return False
    return False

def check_database_connection() -> bool:
    """Check database connectivity"""
    # In practice, test database connection
    return True

# ============================================================================
# 5. Request Queue and Batching
# ============================================================================

@dataclass
class Request:
    id: str
    data: Any
    callback: Callable
    timestamp: float = field(default_factory=time.time)

class BatchProcessor:
    def __init__(self, max_batch_size: int = 8, max_wait_time: float = 0.1,
                 process_func: Callable = None):
        self.max_batch_size = max_batch_size
        self.max_wait_time = max_wait_time
        self.process_func = process_func
        
        self.request_queue = queue.Queue()
        self.running = False
        self.executor = ThreadPoolExecutor(max_workers=4)
    
    def add_request(self, request: Request):
        """Add a request to the processing queue"""
        self.request_queue.put(request)
    
    def start_processing(self):
        """Start the batch processing loop"""
        self.running = True
        
        def process_loop():
            while self.running:
                batch = self._collect_batch()
                if batch:
                    self.executor.submit(self._process_batch, batch)
                else:
                    time.sleep(0.01)  # Short sleep if no requests
        
        thread = threading.Thread(target=process_loop, daemon=True)
        thread.start()
    
    def stop_processing(self):
        """Stop batch processing"""
        self.running = False
        self.executor.shutdown(wait=True)
    
    def _collect_batch(self) -> List[Request]:
        """Collect requests into a batch"""
        batch = []
        start_time = time.time()
        
        while (len(batch) < self.max_batch_size and 
               time.time() - start_time < self.max_wait_time):
            
            try:
                request = self.request_queue.get(timeout=0.01)
                batch.append(request)
            except queue.Empty:
                if batch:  # If we have some requests, process them
                    break
                continue
        
        return batch
    
    def _process_batch(self, batch: List[Request]):
        """Process a batch of requests"""
        try:
            # Extract data from requests
            batch_data = [req.data for req in batch]
            
            # Process batch (this would be your ML model inference)
            if self.process_func:
                results = self.process_func(batch_data)
            else:
                results = [f"processed_{i}" for i in range(len(batch_data))]
            
            # Return results to callbacks
            for request, result in zip(batch, results):
                try:
                    request.callback(result)
                except Exception as e:
                    print(f"Error in callback for request {request.id}: {e}")
                    
        except Exception as e:
            print(f"Error processing batch: {e}")
            # Return error to all callbacks
            for request in batch:
                try:
                    request.callback(None, error=str(e))
                except Exception:
                    pass

# ============================================================================
# 6. Monitoring and Metrics
# ============================================================================

class MetricsCollector:
    def __init__(self):
        self.metrics: Dict[str, List[float]] = {}
        self.counters: Dict[str, int] = {}
        self.lock = threading.Lock()
    
    def record_metric(self, name: str, value: float):
        """Record a metric value"""
        with self.lock:
            if name not in self.metrics:
                self.metrics[name] = []
            self.metrics[name].append(value)
            
            # Keep only last 1000 values
            if len(self.metrics[name]) > 1000:
                self.metrics[name].pop(0)
    
    def increment_counter(self, name: str, value: int = 1):
        """Increment a counter"""
        with self.lock:
            self.counters[name] = self.counters.get(name, 0) + value
    
    def get_metric_stats(self, name: str) -> Dict[str, float]:
        """Get statistics for a metric"""
        with self.lock:
            if name not in self.metrics or not self.metrics[name]:
                return {}
            
            values = self.metrics[name]
            return {
                'count': len(values),
                'mean': sum(values) / len(values),
                'min': min(values),
                'max': max(values),
                'p50': self._percentile(values, 50),
                'p95': self._percentile(values, 95),
                'p99': self._percentile(values, 99)
            }
    
    def get_counter_value(self, name: str) -> int:
        """Get counter value"""
        with self.lock:
            return self.counters.get(name, 0)
    
    def _percentile(self, values: List[float], percentile: int) -> float:
        """Calculate percentile of values"""
        sorted_values = sorted(values)
        index = int(len(sorted_values) * percentile / 100)
        return sorted_values[min(index, len(sorted_values) - 1)]
    
    def export_metrics(self) -> Dict[str, Any]:
        """Export all metrics in a structured format"""
        with self.lock:
            return {
                'metrics': {name: self.get_metric_stats(name) for name in self.metrics},
                'counters': self.counters.copy()
            }

# ============================================================================
# 7. Deployment Manager
# ============================================================================

class DeploymentManager:
    def __init__(self):
        self.load_balancer = LoadBalancer()
        self.auto_scaler = AutoScaler()
        self.health_checker = HealthChecker()
        self.batch_processor = BatchProcessor()
        self.metrics_collector = MetricsCollector()
        self.circuit_breaker = CircuitBreaker()
    
    def initialize(self):
        """Initialize all deployment components"""
        
        # Register health checks
        self.health_checker.register_check("model", check_model_loaded)
        self.health_checker.register_check("gpu", check_gpu_available)
        self.health_checker.register_check("database", check_database_connection)
        
        # Start monitoring
        self.health_checker.start_monitoring()
        
        # Start batch processing
        self.batch_processor.start_processing()
        
        print("Deployment manager initialized successfully")
    
    def add_server_instance(self, server: ServerInstance):
        """Add a new server instance"""
        self.load_balancer.add_server(server)
        print(f"Added server instance: {server.id}")
    
    def process_request(self, request_data: Any) -> Any:
        """Process a request through the deployment pipeline"""
        
        start_time = time.time()
        
        try:
            # Check if system is healthy
            if not self.health_checker.is_healthy():
                raise Exception("System is not healthy")
            
            # Get next server
            server = self.load_balancer.get_next_server()
            if not server:
                raise Exception("No healthy servers available")
            
            # Process request (with circuit breaker)
            @self.circuit_breaker
            def process_with_server():
                # Simulate processing
                time.sleep(0.1)  # Simulate work
                return f"Processed by {server.id}"
            
            result = process_with_server()
            
            # Record metrics
            processing_time = time.time() - start_time
            self.metrics_collector.record_metric("response_time", processing_time)
            self.metrics_collector.increment_counter("requests_success")
            
            # Update server stats
            self.load_balancer.update_server_stats(server.id, processing_time, True)
            
            return result
            
        except Exception as e:
            # Record error metrics
            processing_time = time.time() - start_time
            self.metrics_collector.record_metric("response_time", processing_time)
            self.metrics_collector.increment_counter("requests_error")
            
            raise e
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get overall system status"""
        
        return {
            'health_status': self.health_checker.health_status,
            'is_healthy': self.health_checker.is_healthy(),
            'current_replicas': self.auto_scaler.current_replicas,
            'server_count': len(self.load_balancer.servers),
            'circuit_breaker_state': self.circuit_breaker.state.value,
            'metrics': self.metrics_collector.export_metrics()
        }
    
    def shutdown(self):
        """Gracefully shutdown all components"""
        
        print("Shutting down deployment manager...")
        
        self.health_checker.stop_monitoring()
        self.batch_processor.stop_processing()
        
        print("Deployment manager shutdown complete")

# ============================================================================
# 8. Example Usage
# ============================================================================

def main():
    """Example usage of deployment components"""
    
    # Initialize deployment manager
    deployment = DeploymentManager()
    deployment.initialize()
    
    # Add some server instances
    servers = [
        ServerInstance("server-1", "10.0.1.1", 8080, weight=1.0),
        ServerInstance("server-2", "10.0.1.2", 8080, weight=1.5),
        ServerInstance("server-3", "10.0.1.3", 8080, weight=1.0)
    ]
    
    for server in servers:
        deployment.add_server_instance(server)
    
    # Simulate some requests
    print("Processing sample requests...")
    
    for i in range(10):
        try:
            result = deployment.process_request(f"request-{i}")
            print(f"Request {i}: {result}")
        except Exception as e:
            print(f"Request {i} failed: {e}")
        
        time.sleep(0.1)
    
    # Get system status
    status = deployment.get_system_status()
    print(f"\nSystem Status: {json.dumps(status, indent=2)}")
    
    # Cleanup
    deployment.shutdown()

if __name__ == "__main__":
    main()
