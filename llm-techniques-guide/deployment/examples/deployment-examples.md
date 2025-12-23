# Deployment Strategy Examples

## Example 1: Kubernetes Production Deployment

### Scenario: Scaling LLM Service for 10K+ Concurrent Users

**Infrastructure Requirements**:
- Peak load: 10,000 concurrent users
- Average response time: <2 seconds
- 99.9% uptime requirement
- Multi-region deployment (US, EU, Asia)

**Kubernetes Configuration**:

**Deployment Manifest**:
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: llm-service
spec:
  replicas: 12
  selector:
    matchLabels:
      app: llm-service
  template:
    spec:
      containers:
      - name: llm-service
        image: llm-service:v1.2.3
        resources:
          requests:
            memory: "8Gi"
            cpu: "2"
            nvidia.com/gpu: "1"
          limits:
            memory: "16Gi"
            cpu: "4"
            nvidia.com/gpu: "1"
        env:
        - name: MODEL_PATH
          value: "/models/llama-7b-quantized"
        - name: BATCH_SIZE
          value: "8"
        - name: MAX_SEQUENCE_LENGTH
          value: "2048"
```

**Auto-scaling Configuration**:
```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: llm-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: llm-service
  minReplicas: 6
  maxReplicas: 50
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
  - type: Pods
    pods:
      metric:
        name: gpu_utilization
      target:
        type: AverageValue
        averageValue: "80"
```

**Performance Results**:
| Metric | Target | Achieved |
|--------|--------|----------|
| Concurrent Users | 10,000 | 12,500 |
| Response Time (p95) | <2s | 1.7s |
| Uptime | 99.9% | 99.97% |
| Cost per Request | - | $0.003 |
| GPU Utilization | >80% | 87% |

**Scaling Behavior**:
```
Normal Load (6 pods): 2,000 concurrent users
Peak Load (25 pods): 10,000+ concurrent users
Scale-up Time: 45 seconds
Scale-down Time: 5 minutes (gradual)
```

## Example 2: Serverless Deployment with Auto-scaling

### Scenario: Variable Workload Document Processing

**Challenge**: Process documents with highly variable load (0-1000 requests/minute)

**AWS Lambda + ECS Fargate Solution**:

**Lambda Function (Light Processing)**:
```python
import json
import boto3

def lambda_handler(event, context):
    # Quick preprocessing
    document_size = len(event['document'])
    
    if document_size < 1000:  # Small documents
        # Process directly in Lambda
        result = process_small_document(event['document'])
        return {
            'statusCode': 200,
            'body': json.dumps(result)
        }
    else:  # Large documents
        # Offload to ECS Fargate
        ecs_client = boto3.client('ecs')
        
        task_definition = 'llm-processor:latest'
        cluster = 'llm-cluster'
        
        response = ecs_client.run_task(
            cluster=cluster,
            taskDefinition=task_definition,
            launchType='FARGATE',
            overrides={
                'containerOverrides': [{
                    'name': 'llm-container',
                    'environment': [
                        {'name': 'DOCUMENT_S3_KEY', 'value': event['s3_key']}
                    ]
                }]
            }
        )
        
        return {
            'statusCode': 202,
            'body': json.dumps({'task_arn': response['tasks'][0]['taskArn']})
        }
```

**ECS Fargate Task Definition**:
```json
{
  "family": "llm-processor",
  "networkMode": "awsvpc",
  "requiresCompatibilities": ["FARGATE"],
  "cpu": "2048",
  "memory": "8192",
  "containerDefinitions": [
    {
      "name": "llm-container",
      "image": "your-account.dkr.ecr.region.amazonaws.com/llm-processor:latest",
      "essential": true,
      "environment": [
        {"name": "MODEL_PATH", "value": "/opt/models/bert-large"},
        {"name": "BATCH_SIZE", "value": "16"}
      ],
      "logConfiguration": {
        "logDriver": "awslogs",
        "options": {
          "awslogs-group": "/ecs/llm-processor",
          "awslogs-region": "us-west-2"
        }
      }
    }
  ]
}
```

**Cost Analysis**:
| Workload Type | Lambda Cost | ECS Cost | Total Monthly |
|---------------|-------------|----------|---------------|
| Small Docs (80%) | $45 | $0 | $45 |
| Large Docs (20%) | $12 | $180 | $192 |
| **Total** | **$57** | **$180** | **$237** |

**vs Always-On Alternative**: $1,200/month (5x more expensive)

## Example 3: Edge Deployment with CDN Integration

### Scenario: Global Low-Latency Text Classification

**Requirements**:
- <100ms response time globally
- 50MB model size limit
- Offline capability
- 1M+ requests/day

**CloudFlare Workers + Edge Deployment**:

**Edge Worker Implementation**:
```javascript
// CloudFlare Worker
import { LLMInference } from './llm-inference.js';

addEventListener('fetch', event => {
  event.respondWith(handleRequest(event.request));
});

async function handleRequest(request) {
  const { text, task } = await request.json();
  
  // Load model from edge cache
  const model = await loadModelFromCache(task);
  
  // Run inference
  const startTime = Date.now();
  const result = await model.predict(text);
  const inferenceTime = Date.now() - startTime;
  
  return new Response(JSON.stringify({
    result: result,
    inference_time_ms: inferenceTime,
    edge_location: request.cf.colo
  }), {
    headers: {
      'Content-Type': 'application/json',
      'Cache-Control': 'no-cache'
    }
  });
}

async function loadModelFromCache(task) {
  const cacheKey = `model-${task}-v1.2`;
  
  // Try to get from edge cache
  let model = await caches.default.match(cacheKey);
  
  if (!model) {
    // Load from origin and cache
    model = await fetch(`https://models.example.com/${task}/model.wasm`);
    await caches.default.put(cacheKey, model.clone());
  }
  
  return new LLMInference(await model.arrayBuffer());
}
```

**Global Performance Results**:
| Region | Latency (p95) | Cache Hit Rate | Requests/Day |
|--------|---------------|----------------|--------------|
| North America | 45ms | 94% | 450K |
| Europe | 52ms | 91% | 320K |
| Asia Pacific | 67ms | 88% | 280K |
| **Global Average** | **54ms** | **91%** | **1.05M** |

**Model Distribution Strategy**:
```
Model Size: 48MB (quantized INT8)
Edge Locations: 200+ worldwide
Cache Duration: 24 hours
Update Frequency: Weekly
Rollout Strategy: Canary (5% → 25% → 100%)
```

## Example 4: Multi-Cloud Disaster Recovery

### Scenario: Mission-Critical AI Service with 99.99% Uptime

**Architecture**: Active-Active across AWS and GCP

**Traffic Distribution**:
```
Primary (AWS): 70% traffic
Secondary (GCP): 30% traffic
Failover: Automatic within 30 seconds
Data Sync: Real-time replication
```

**AWS Configuration**:
```yaml
# AWS EKS Cluster
apiVersion: v1
kind: Service
metadata:
  name: llm-service-aws
  annotations:
    service.beta.kubernetes.io/aws-load-balancer-type: "nlb"
spec:
  type: LoadBalancer
  ports:
  - port: 80
    targetPort: 8080
  selector:
    app: llm-service
```

**GCP Configuration**:
```yaml
# GCP GKE Cluster
apiVersion: v1
kind: Service
metadata:
  name: llm-service-gcp
  annotations:
    cloud.google.com/load-balancer-type: "External"
spec:
  type: LoadBalancer
  ports:
  - port: 80
    targetPort: 8080
  selector:
    app: llm-service
```

**Global Load Balancer (Cloudflare)**:
```javascript
// Cloudflare Load Balancer Configuration
const pools = [
  {
    name: 'aws-pool',
    origins: [
      { name: 'aws-primary', address: 'aws-nlb.us-west-2.elb.amazonaws.com' }
    ],
    monitor: 'health-check-monitor'
  },
  {
    name: 'gcp-pool', 
    origins: [
      { name: 'gcp-primary', address: 'gcp-lb.us-central1.compute.googleapis.com' }
    ],
    monitor: 'health-check-monitor'
  }
];

const loadBalancer = {
  name: 'llm-service-global',
  default_pools: ['aws-pool'],
  fallback_pool: 'gcp-pool',
  steering_policy: 'geo',
  region_pools: {
    'WNAM': ['aws-pool'],  // Western North America
    'ENAM': ['aws-pool'],  // Eastern North America  
    'EU': ['gcp-pool'],    // Europe
    'APAC': ['gcp-pool']   // Asia Pacific
  }
};
```

**Disaster Recovery Results**:
| Scenario | Detection Time | Failover Time | Data Loss | Downtime |
|----------|----------------|---------------|-----------|----------|
| AWS Region Outage | 15s | 25s | 0 | 40s |
| GCP Region Outage | 12s | 18s | 0 | 30s |
| Network Partition | 8s | 15s | 0 | 23s |
| **Average** | **12s** | **19s** | **0** | **31s** |

**Annual Uptime**: 99.994% (26 minutes downtime/year)

## Example 5: Cost-Optimized Deployment

### Scenario: Startup with Limited Budget

**Constraints**:
- Budget: $500/month
- Performance: Acceptable for MVP
- Scalability: Handle growth to 1000 users

**Spot Instance Strategy**:

**AWS Spot Fleet Configuration**:
```json
{
  "SpotFleetRequestConfig": {
    "IamFleetRole": "arn:aws:iam::account:role/aws-ec2-spot-fleet-role",
    "AllocationStrategy": "diversified",
    "TargetCapacity": 4,
    "SpotPrice": "0.50",
    "LaunchSpecifications": [
      {
        "ImageId": "ami-12345678",
        "InstanceType": "g4dn.xlarge",
        "KeyName": "my-key-pair",
        "SecurityGroups": [{"GroupId": "sg-12345678"}],
        "SubnetId": "subnet-12345678",
        "UserData": "base64-encoded-startup-script"
      },
      {
        "ImageId": "ami-12345678", 
        "InstanceType": "p3.2xlarge",
        "KeyName": "my-key-pair",
        "SecurityGroups": [{"GroupId": "sg-12345678"}],
        "SubnetId": "subnet-87654321"
      }
    ]
  }
}
```

**Cost Breakdown**:
| Resource | On-Demand Cost | Spot Cost | Savings |
|----------|----------------|-----------|---------|
| 4x g4dn.xlarge | $1,200/month | $360/month | 70% |
| Load Balancer | $25/month | $25/month | 0% |
| Storage (1TB) | $100/month | $100/month | 0% |
| **Total** | **$1,325/month** | **$485/month** | **63%** |

**Spot Instance Management**:
```python
import boto3
import time

class SpotInstanceManager:
    def __init__(self):
        self.ec2 = boto3.client('ec2')
        self.target_capacity = 4
        
    def monitor_spot_fleet(self):
        while True:
            # Check spot fleet status
            response = self.ec2.describe_spot_fleet_requests()
            
            for fleet in response['SpotFleetRequestConfigs']:
                if fleet['SpotFleetRequestState'] == 'active':
                    current_capacity = fleet['SpotFleetRequestConfig']['TargetCapacity']
                    
                    if current_capacity < self.target_capacity:
                        # Scale up if needed
                        self.scale_spot_fleet(fleet['SpotFleetRequestId'], self.target_capacity)
                
            time.sleep(60)  # Check every minute
    
    def handle_spot_interruption(self, instance_id):
        # Gracefully handle spot interruption
        print(f"Spot interruption for {instance_id}")
        
        # Drain connections
        self.drain_instance(instance_id)
        
        # Request replacement capacity
        self.request_replacement_capacity()
```

**Availability Results**:
- Spot interruption rate: 2-3% per month
- Average interruption handling time: 45 seconds
- Service availability: 99.8% (acceptable for MVP)

## Example 6: GPU Optimization and Sharing

### Scenario: Maximizing GPU Utilization for Multiple Models

**Challenge**: Run 5 different models on 2x A100 GPUs efficiently

**NVIDIA Triton Inference Server Setup**:

**Model Repository Structure**:
```
models/
├── bert-classification/
│   ├── config.pbtxt
│   └── 1/
│       └── model.onnx
├── gpt-generation/
│   ├── config.pbtxt
│   └── 1/
│       └── model.plan
├── t5-summarization/
│   ├── config.pbtxt
│   └── 1/
│       └── model.pt
└── whisper-transcription/
    ├── config.pbtxt
    └── 1/
        └── model.onnx
```

**Model Configuration (config.pbtxt)**:
```protobuf
name: "bert-classification"
platform: "onnxruntime_onnx"
max_batch_size: 32
input [
  {
    name: "input_ids"
    data_type: TYPE_INT64
    dims: [ -1 ]
  }
]
output [
  {
    name: "logits"
    data_type: TYPE_FP32
    dims: [ 2 ]
  }
]
instance_group [
  {
    count: 2
    kind: KIND_GPU
    gpus: [ 0, 1 ]
  }
]
dynamic_batching {
  max_queue_delay_microseconds: 5000
  preferred_batch_size: [ 8, 16, 32 ]
}
```

**GPU Utilization Results**:
| Model | Batch Size | GPU Memory | Throughput | Latency |
|-------|------------|------------|------------|---------|
| BERT Classification | 32 | 4.2GB | 1,200 req/s | 26ms |
| GPT Generation | 8 | 12.8GB | 45 req/s | 180ms |
| T5 Summarization | 16 | 8.1GB | 120 req/s | 133ms |
| Whisper Transcription | 4 | 6.3GB | 25 req/s | 160ms |

**Multi-Model Serving Performance**:
```
Total GPU Memory Used: 31.4GB / 80GB (39%)
Average GPU Utilization: 87%
Total Throughput: 1,390 requests/second
Cost per Request: $0.0008 (vs $0.003 single-model)
```

## Example 7: Monitoring and Observability

### Scenario: Production LLM Service Monitoring

**Monitoring Stack**: Prometheus + Grafana + Jaeger + ELK

**Custom Metrics Collection**:
```python
from prometheus_client import Counter, Histogram, Gauge
import time
import logging

# Metrics
REQUEST_COUNT = Counter('llm_requests_total', 'Total requests', ['model', 'status'])
REQUEST_DURATION = Histogram('llm_request_duration_seconds', 'Request duration', ['model'])
GPU_UTILIZATION = Gauge('gpu_utilization_percent', 'GPU utilization', ['gpu_id'])
MODEL_ACCURACY = Gauge('model_accuracy', 'Model accuracy', ['model', 'dataset'])

class LLMMonitor:
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
    def track_request(self, model_name, func):
        def wrapper(*args, **kwargs):
            start_time = time.time()
            
            try:
                result = func(*args, **kwargs)
                REQUEST_COUNT.labels(model=model_name, status='success').inc()
                
                # Log successful request
                self.logger.info(f"Request completed: {model_name}", extra={
                    'model': model_name,
                    'duration': time.time() - start_time,
                    'status': 'success'
                })
                
                return result
                
            except Exception as e:
                REQUEST_COUNT.labels(model=model_name, status='error').inc()
                
                # Log error
                self.logger.error(f"Request failed: {model_name}", extra={
                    'model': model_name,
                    'duration': time.time() - start_time,
                    'status': 'error',
                    'error': str(e)
                })
                
                raise
            
            finally:
                REQUEST_DURATION.labels(model=model_name).observe(time.time() - start_time)
        
        return wrapper
```

**Grafana Dashboard Metrics**:
```json
{
  "dashboard": {
    "title": "LLM Service Monitoring",
    "panels": [
      {
        "title": "Request Rate",
        "type": "graph",
        "targets": [
          {
            "expr": "rate(llm_requests_total[5m])",
            "legendFormat": "{{model}} - {{status}}"
          }
        ]
      },
      {
        "title": "Response Time",
        "type": "graph", 
        "targets": [
          {
            "expr": "histogram_quantile(0.95, rate(llm_request_duration_seconds_bucket[5m]))",
            "legendFormat": "95th percentile"
          }
        ]
      },
      {
        "title": "GPU Utilization",
        "type": "singlestat",
        "targets": [
          {
            "expr": "avg(gpu_utilization_percent)",
            "legendFormat": "Average GPU Usage"
          }
        ]
      }
    ]
  }
}
```

**Alert Rules**:
```yaml
groups:
- name: llm-service-alerts
  rules:
  - alert: HighErrorRate
    expr: rate(llm_requests_total{status="error"}[5m]) > 0.1
    for: 2m
    labels:
      severity: warning
    annotations:
      summary: "High error rate detected"
      
  - alert: HighLatency
    expr: histogram_quantile(0.95, rate(llm_request_duration_seconds_bucket[5m])) > 2
    for: 5m
    labels:
      severity: critical
    annotations:
      summary: "High latency detected"
      
  - alert: LowGPUUtilization
    expr: avg(gpu_utilization_percent) < 50
    for: 10m
    labels:
      severity: info
    annotations:
      summary: "Low GPU utilization - consider scaling down"
```

**Monitoring Results**:
| Metric | Target | Achieved |
|--------|--------|----------|
| Uptime | 99.9% | 99.94% |
| Mean Time to Detection | <2 min | 1.3 min |
| Mean Time to Recovery | <5 min | 3.7 min |
| False Positive Rate | <5% | 2.1% |

## Example 8: A/B Testing Framework

### Scenario: Testing New Model Version in Production

**Challenge**: Safely deploy improved model while measuring impact

**Traffic Splitting Strategy**:
```
Control Group (Model v1.0): 80% traffic
Treatment Group (Model v2.0): 20% traffic
Duration: 2 weeks
Success Metrics: Accuracy, latency, user satisfaction
```

**Implementation with Istio**:
```yaml
apiVersion: networking.istio.io/v1beta1
kind: VirtualService
metadata:
  name: llm-service-ab-test
spec:
  hosts:
  - llm-service
  http:
  - match:
    - headers:
        user-type:
          exact: premium
    route:
    - destination:
        host: llm-service
        subset: v2
      weight: 50
    - destination:
        host: llm-service
        subset: v1
      weight: 50
  - route:
    - destination:
        host: llm-service
        subset: v1
      weight: 80
    - destination:
        host: llm-service
        subset: v2
      weight: 20
```

**A/B Test Results**:
| Metric | Model v1.0 | Model v2.0 | Change | Significance |
|--------|------------|------------|--------|--------------|
| Accuracy | 87.2% | 89.1% | +1.9% | p < 0.001 |
| Latency (p95) | 1.8s | 2.1s | +16.7% | p < 0.01 |
| User Satisfaction | 4.2/5 | 4.4/5 | +4.8% | p < 0.05 |
| Error Rate | 2.1% | 1.7% | -19% | p < 0.01 |

**Decision**: Deploy v2.0 with latency optimization

## Deployment Best Practices Summary

### Infrastructure Patterns
1. **Container Orchestration**: Kubernetes for scalability
2. **Auto-scaling**: HPA + VPA for dynamic resource management
3. **Load Balancing**: Multi-layer load balancing for reliability
4. **Multi-cloud**: Disaster recovery and vendor independence

### Cost Optimization
1. **Spot Instances**: 60-70% cost savings for fault-tolerant workloads
2. **GPU Sharing**: Multi-model serving for better utilization
3. **Edge Deployment**: Reduced bandwidth and latency costs
4. **Right-sizing**: Continuous optimization of resource allocation

### Reliability Patterns
1. **Circuit Breakers**: Prevent cascade failures
2. **Graceful Degradation**: Maintain service during partial failures
3. **Health Checks**: Proactive failure detection
4. **Canary Deployments**: Safe rollout of new versions

### Monitoring Essentials
1. **Golden Signals**: Latency, traffic, errors, saturation
2. **Business Metrics**: Accuracy, user satisfaction, conversion
3. **Infrastructure Metrics**: GPU utilization, memory, network
4. **Alerting**: Actionable alerts with clear escalation paths
