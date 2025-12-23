"""
LLM Usage Methods - Code Implementations
"""

import asyncio
import time
import json
from typing import List, Dict, Any, Optional, Callable, AsyncGenerator
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from enum import Enum
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import queue

# ============================================================================
# 1. Sequential LLM Implementation
# ============================================================================

@dataclass
class LLMStep:
    name: str
    prompt_template: str
    input_keys: List[str]
    output_key: str
    model: str = "gpt-3.5-turbo"
    temperature: float = 0.1

class SequentialLLM:
    def __init__(self, llm_client):
        self.llm_client = llm_client
        self.steps: List[LLMStep] = []
        self.context: Dict[str, Any] = {}
    
    def add_step(self, step: LLMStep) -> 'SequentialLLM':
        """Add a step to the sequential pipeline"""
        self.steps.append(step)
        return self
    
    def execute(self, initial_input: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the sequential pipeline"""
        
        self.context = initial_input.copy()
        
        for step in self.steps:
            print(f"Executing step: {step.name}")
            
            # Build prompt with current context
            prompt = self._build_prompt(step)
            
            # Call LLM
            response = self.llm_client.chat.completions.create(
                model=step.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=step.temperature
            )
            
            # Store result in context
            result = response.choices[0].message.content
            self.context[step.output_key] = result
            
            print(f"Step {step.name} completed")
        
        return self.context
    
    def _build_prompt(self, step: LLMStep) -> str:
        """Build prompt using template and context"""
        
        prompt_data = {}
        for key in step.input_keys:
            if key in self.context:
                prompt_data[key] = self.context[key]
            else:
                raise ValueError(f"Missing required input: {key}")
        
        return step.prompt_template.format(**prompt_data)

# Example usage
def create_research_pipeline():
    """Create a research analysis pipeline"""
    
    pipeline = SequentialLLM(llm_client=None)  # Replace with actual client
    
    pipeline.add_step(LLMStep(
        name="extract_info",
        prompt_template="Extract key information from this paper: {paper_text}",
        input_keys=["paper_text"],
        output_key="extracted_info"
    )).add_step(LLMStep(
        name="analyze_methodology",
        prompt_template="Analyze the methodology: {extracted_info}",
        input_keys=["extracted_info"],
        output_key="methodology_analysis"
    )).add_step(LLMStep(
        name="synthesize",
        prompt_template="Synthesize analysis: {extracted_info} {methodology_analysis}",
        input_keys=["extracted_info", "methodology_analysis"],
        output_key="final_analysis"
    ))
    
    return pipeline

# ============================================================================
# 2. LLM with Tools Implementation
# ============================================================================

@dataclass
class Tool:
    name: str
    description: str
    function: Callable
    parameters: Dict[str, Any]

class ToolRegistry:
    def __init__(self):
        self.tools: Dict[str, Tool] = {}
    
    def register(self, tool: Tool):
        """Register a tool"""
        self.tools[tool.name] = tool
    
    def get_tool_descriptions(self) -> str:
        """Get formatted tool descriptions for LLM"""
        descriptions = []
        for tool in self.tools.values():
            desc = f"{tool.name}: {tool.description}"
            if tool.parameters:
                params = ", ".join(f"{k}: {v}" for k, v in tool.parameters.items())
                desc += f" Parameters: {params}"
            descriptions.append(desc)
        return "\n".join(descriptions)
    
    def execute_tool(self, tool_name: str, **kwargs) -> Any:
        """Execute a tool with given parameters"""
        if tool_name not in self.tools:
            raise ValueError(f"Tool {tool_name} not found")
        
        tool = self.tools[tool_name]
        return tool.function(**kwargs)

class LLMWithTools:
    def __init__(self, llm_client, tool_registry: ToolRegistry):
        self.llm_client = llm_client
        self.tool_registry = tool_registry
        self.max_iterations = 10
    
    def process_query(self, query: str) -> str:
        """Process query with tool usage"""
        
        conversation_history = []
        
        for iteration in range(self.max_iterations):
            # Build prompt with available tools
            prompt = self._build_tool_prompt(query, conversation_history)
            
            # Get LLM response
            response = self.llm_client.chat.completions.create(
                model="gpt-4",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1
            )
            
            response_text = response.choices[0].message.content
            conversation_history.append(f"Assistant: {response_text}")
            
            # Check if LLM wants to use a tool
            tool_call = self._parse_tool_call(response_text)
            
            if tool_call:
                # Execute tool
                try:
                    tool_result = self.tool_registry.execute_tool(
                        tool_call["name"], 
                        **tool_call["parameters"]
                    )
                    conversation_history.append(f"Tool Result: {tool_result}")
                except Exception as e:
                    conversation_history.append(f"Tool Error: {str(e)}")
            else:
                # No tool call, return final response
                return response_text
        
        return "Max iterations reached"
    
    def _build_tool_prompt(self, query: str, history: List[str]) -> str:
        """Build prompt with tool information"""
        
        tools_desc = self.tool_registry.get_tool_descriptions()
        
        prompt = f"""
You have access to the following tools:
{tools_desc}

To use a tool, respond with: TOOL_CALL: tool_name(param1=value1, param2=value2)

Conversation history:
{chr(10).join(history)}

User query: {query}

How can I help you?
"""
        return prompt
    
    def _parse_tool_call(self, response: str) -> Optional[Dict[str, Any]]:
        """Parse tool call from LLM response"""
        
        if "TOOL_CALL:" not in response:
            return None
        
        # Simple parsing (in practice, use more robust parsing)
        try:
            tool_line = response.split("TOOL_CALL:")[1].strip().split("\n")[0]
            tool_name = tool_line.split("(")[0].strip()
            
            # Extract parameters (simplified)
            if "(" in tool_line and ")" in tool_line:
                params_str = tool_line.split("(")[1].split(")")[0]
                parameters = {}
                
                if params_str.strip():
                    for param in params_str.split(","):
                        if "=" in param:
                            key, value = param.split("=", 1)
                            parameters[key.strip()] = value.strip().strip('"\'')
                
                return {"name": tool_name, "parameters": parameters}
        
        except Exception:
            return None
        
        return None

# Example tools
def get_stock_price(symbol: str) -> str:
    """Mock stock price tool"""
    prices = {"AAPL": 150.25, "GOOGL": 2800.50, "TSLA": 248.50}
    return f"${prices.get(symbol, 100.00)}"

def get_weather(location: str) -> str:
    """Mock weather tool"""
    return f"Weather in {location}: 72°F, Sunny"

def calculate(expression: str) -> str:
    """Safe calculator tool"""
    try:
        # In practice, use a safe math evaluator
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"Error: {str(e)}"

# ============================================================================
# 3. Multi-Modal LLM Implementation
# ============================================================================

class ModalityType(Enum):
    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"

@dataclass
class MultiModalInput:
    content: Any
    modality: ModalityType
    metadata: Dict[str, Any] = field(default_factory=dict)

class MultiModalLLM:
    def __init__(self, llm_client):
        self.llm_client = llm_client
        self.processors = {
            ModalityType.TEXT: self._process_text,
            ModalityType.IMAGE: self._process_image,
            ModalityType.AUDIO: self._process_audio,
            ModalityType.VIDEO: self._process_video
        }
    
    def process_multimodal(self, inputs: List[MultiModalInput], query: str) -> str:
        """Process multi-modal inputs"""
        
        processed_inputs = []
        
        for input_item in inputs:
            processor = self.processors[input_item.modality]
            processed = processor(input_item)
            processed_inputs.append(processed)
        
        # Combine all processed inputs
        combined_context = self._combine_modalities(processed_inputs)
        
        # Generate response
        prompt = f"""
Context from multiple sources:
{combined_context}

User query: {query}

Please provide a comprehensive response based on all the provided information.
"""
        
        response = self.llm_client.chat.completions.create(
            model="gpt-4-vision-preview",  # Multi-modal model
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1
        )
        
        return response.choices[0].message.content
    
    def _process_text(self, input_item: MultiModalInput) -> str:
        """Process text input"""
        return f"Text content: {input_item.content}"
    
    def _process_image(self, input_item: MultiModalInput) -> str:
        """Process image input"""
        # In practice, use vision model to analyze image
        return f"Image analysis: {input_item.metadata.get('description', 'Image content')}"
    
    def _process_audio(self, input_item: MultiModalInput) -> str:
        """Process audio input"""
        # In practice, use speech-to-text
        return f"Audio transcript: {input_item.metadata.get('transcript', 'Audio content')}"
    
    def _process_video(self, input_item: MultiModalInput) -> str:
        """Process video input"""
        # In practice, extract frames and audio
        return f"Video analysis: {input_item.metadata.get('summary', 'Video content')}"
    
    def _combine_modalities(self, processed_inputs: List[str]) -> str:
        """Combine processed inputs from different modalities"""
        return "\n\n".join(processed_inputs)

# ============================================================================
# 4. Conversational LLM with Memory
# ============================================================================

@dataclass
class ConversationTurn:
    user_message: str
    assistant_message: str
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

class ConversationMemory:
    def __init__(self, max_turns: int = 20, max_context_length: int = 4000):
        self.max_turns = max_turns
        self.max_context_length = max_context_length
        self.turns: List[ConversationTurn] = []
        self.user_profile: Dict[str, Any] = {}
        self.long_term_memory: Dict[str, Any] = {}
    
    def add_turn(self, user_message: str, assistant_message: str, metadata: Dict = None):
        """Add a conversation turn"""
        turn = ConversationTurn(
            user_message=user_message,
            assistant_message=assistant_message,
            metadata=metadata or {}
        )
        self.turns.append(turn)
        
        # Trim if too many turns
        if len(self.turns) > self.max_turns:
            # Move old turns to long-term memory summary
            old_turn = self.turns.pop(0)
            self._archive_turn(old_turn)
    
    def get_context(self) -> str:
        """Get conversation context for LLM"""
        context_parts = []
        
        # Add user profile if available
        if self.user_profile:
            profile_str = ", ".join(f"{k}: {v}" for k, v in self.user_profile.items())
            context_parts.append(f"User Profile: {profile_str}")
        
        # Add conversation history
        for turn in self.turns:
            context_parts.append(f"User: {turn.user_message}")
            context_parts.append(f"Assistant: {turn.assistant_message}")
        
        context = "\n".join(context_parts)
        
        # Truncate if too long
        if len(context) > self.max_context_length:
            context = context[-self.max_context_length:]
        
        return context
    
    def update_profile(self, key: str, value: Any):
        """Update user profile"""
        self.user_profile[key] = value
    
    def _archive_turn(self, turn: ConversationTurn):
        """Archive old turn to long-term memory"""
        # Simplified archiving - in practice, use summarization
        if "archived_turns" not in self.long_term_memory:
            self.long_term_memory["archived_turns"] = []
        
        self.long_term_memory["archived_turns"].append({
            "summary": turn.user_message[:100] + "...",
            "timestamp": turn.timestamp
        })

class ConversationalLLM:
    def __init__(self, llm_client):
        self.llm_client = llm_client
        self.memory = ConversationMemory()
        self.system_prompt = "You are a helpful assistant with memory of our conversation."
    
    def chat(self, user_message: str) -> str:
        """Process a chat message with conversation memory"""
        
        # Get conversation context
        context = self.memory.get_context()
        
        # Build prompt with context
        prompt = f"""
{self.system_prompt}

Previous conversation:
{context}

Current user message: {user_message}

Please respond naturally, taking into account our conversation history.
"""
        
        # Get LLM response
        response = self.llm_client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7
        )
        
        assistant_message = response.choices[0].message.content
        
        # Store in memory
        self.memory.add_turn(user_message, assistant_message)
        
        # Extract any profile updates (simplified)
        self._update_profile_from_message(user_message)
        
        return assistant_message
    
    def _update_profile_from_message(self, message: str):
        """Extract profile information from user message"""
        # Simplified profile extraction
        if "my name is" in message.lower():
            name = message.lower().split("my name is")[1].split()[0]
            self.memory.update_profile("name", name)

# ============================================================================
# 5. Batch LLM Processing
# ============================================================================

class BatchProcessor:
    def __init__(self, llm_client, batch_size: int = 10, max_workers: int = 4):
        self.llm_client = llm_client
        self.batch_size = batch_size
        self.max_workers = max_workers
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
    
    def process_batch(self, inputs: List[str], prompt_template: str) -> List[str]:
        """Process a batch of inputs"""
        
        results = []
        
        # Split into batches
        for i in range(0, len(inputs), self.batch_size):
            batch = inputs[i:i + self.batch_size]
            
            # Process batch in parallel
            futures = []
            for input_text in batch:
                future = self.executor.submit(self._process_single, input_text, prompt_template)
                futures.append(future)
            
            # Collect results
            for future in as_completed(futures):
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    results.append(f"Error: {str(e)}")
        
        return results
    
    def _process_single(self, input_text: str, prompt_template: str) -> str:
        """Process a single input"""
        
        prompt = prompt_template.format(input=input_text)
        
        response = self.llm_client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1
        )
        
        return response.choices[0].message.content

# ============================================================================
# 6. Streaming LLM Implementation
# ============================================================================

class StreamingLLM:
    def __init__(self, llm_client):
        self.llm_client = llm_client
    
    async def stream_response(self, prompt: str) -> AsyncGenerator[str, None]:
        """Stream LLM response token by token"""
        
        # Create streaming request
        stream = self.llm_client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            stream=True
        )
        
        # Yield tokens as they arrive
        for chunk in stream:
            if chunk.choices[0].delta.content is not None:
                yield chunk.choices[0].delta.content
    
    async def stream_with_buffer(self, prompt: str, buffer_size: int = 5) -> AsyncGenerator[str, None]:
        """Stream with buffering for smoother delivery"""
        
        buffer = []
        
        async for token in self.stream_response(prompt):
            buffer.append(token)
            
            if len(buffer) >= buffer_size:
                yield "".join(buffer)
                buffer = []
        
        # Yield remaining buffer
        if buffer:
            yield "".join(buffer)

# ============================================================================
# 7. Ensemble LLM Implementation
# ============================================================================

@dataclass
class EnsembleModel:
    name: str
    model_id: str
    weight: float
    temperature: float = 0.1

class EnsembleLLM:
    def __init__(self, llm_client):
        self.llm_client = llm_client
        self.models: List[EnsembleModel] = []
    
    def add_model(self, model: EnsembleModel):
        """Add a model to the ensemble"""
        self.models.append(model)
    
    def generate_ensemble_response(self, prompt: str, voting_strategy: str = "weighted") -> str:
        """Generate response using ensemble of models"""
        
        responses = []
        
        # Get responses from all models
        for model in self.models:
            response = self.llm_client.chat.completions.create(
                model=model.model_id,
                messages=[{"role": "user", "content": prompt}],
                temperature=model.temperature
            )
            
            responses.append({
                "model": model.name,
                "response": response.choices[0].message.content,
                "weight": model.weight
            })
        
        # Combine responses based on strategy
        if voting_strategy == "weighted":
            return self._weighted_combination(responses)
        elif voting_strategy == "majority":
            return self._majority_vote(responses)
        else:
            return self._simple_average(responses)
    
    def _weighted_combination(self, responses: List[Dict]) -> str:
        """Combine responses using weighted average"""
        
        # For simplicity, return the response from the highest-weighted model
        # In practice, you might use more sophisticated combination methods
        best_response = max(responses, key=lambda x: x["weight"])
        return best_response["response"]
    
    def _majority_vote(self, responses: List[Dict]) -> str:
        """Use majority voting (simplified)"""
        
        # For text responses, this is complex - simplified implementation
        return responses[0]["response"]
    
    def _simple_average(self, responses: List[Dict]) -> str:
        """Simple average (return first response for text)"""
        
        return responses[0]["response"]

# ============================================================================
# 8. Self-Correcting LLM Implementation
# ============================================================================

class SelfCorrectingLLM:
    def __init__(self, llm_client):
        self.llm_client = llm_client
        self.max_iterations = 5
    
    def generate_with_correction(self, prompt: str, quality_threshold: float = 0.8) -> str:
        """Generate response with self-correction"""
        
        current_response = ""
        
        for iteration in range(self.max_iterations):
            # Generate or improve response
            if iteration == 0:
                current_response = self._generate_initial_response(prompt)
            else:
                current_response = self._improve_response(prompt, current_response, critique)
            
            # Self-critique
            critique = self._critique_response(prompt, current_response)
            
            # Check if good enough
            if critique["quality_score"] >= quality_threshold:
                break
        
        return current_response
    
    def _generate_initial_response(self, prompt: str) -> str:
        """Generate initial response"""
        
        response = self.llm_client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7
        )
        
        return response.choices[0].message.content
    
    def _critique_response(self, prompt: str, response: str) -> Dict[str, Any]:
        """Critique the response"""
        
        critique_prompt = f"""
Original request: {prompt}
Generated response: {response}

Please critique this response on a scale of 0-1 for:
1. Accuracy
2. Completeness  
3. Clarity
4. Relevance

Provide specific feedback on what could be improved.
Format as JSON: {{"accuracy": 0.8, "completeness": 0.7, "clarity": 0.9, "relevance": 0.8, "feedback": "specific feedback", "quality_score": 0.8}}
"""
        
        critique_response = self.llm_client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": critique_prompt}],
            temperature=0.1
        )
        
        try:
            return json.loads(critique_response.choices[0].message.content)
        except:
            return {"quality_score": 0.5, "feedback": "Could not parse critique"}
    
    def _improve_response(self, prompt: str, current_response: str, critique: Dict) -> str:
        """Improve response based on critique"""
        
        improvement_prompt = f"""
Original request: {prompt}
Current response: {current_response}
Critique: {critique.get('feedback', 'No specific feedback')}

Please improve the response addressing the critique points.
"""
        
        improved_response = self.llm_client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": improvement_prompt}],
            temperature=0.5
        )
        
        return improved_response.choices[0].message.content

# ============================================================================
# 9. Usage Pattern Factory
# ============================================================================

class LLMUsageFactory:
    """Factory for creating different LLM usage patterns"""
    
    @staticmethod
    def create_sequential_llm(llm_client) -> SequentialLLM:
        return SequentialLLM(llm_client)
    
    @staticmethod
    def create_tool_llm(llm_client) -> LLMWithTools:
        registry = ToolRegistry()
        
        # Register common tools
        registry.register(Tool("get_stock_price", "Get stock price", get_stock_price, {"symbol": "str"}))
        registry.register(Tool("get_weather", "Get weather info", get_weather, {"location": "str"}))
        registry.register(Tool("calculate", "Calculate expression", calculate, {"expression": "str"}))
        
        return LLMWithTools(llm_client, registry)
    
    @staticmethod
    def create_conversational_llm(llm_client) -> ConversationalLLM:
        return ConversationalLLM(llm_client)
    
    @staticmethod
    def create_batch_processor(llm_client, batch_size: int = 10) -> BatchProcessor:
        return BatchProcessor(llm_client, batch_size)
    
    @staticmethod
    def create_streaming_llm(llm_client) -> StreamingLLM:
        return StreamingLLM(llm_client)
    
    @staticmethod
    def create_ensemble_llm(llm_client) -> EnsembleLLM:
        ensemble = EnsembleLLM(llm_client)
        
        # Add default models
        ensemble.add_model(EnsembleModel("gpt-4", "gpt-4", 0.6))
        ensemble.add_model(EnsembleModel("gpt-3.5", "gpt-3.5-turbo", 0.4))
        
        return ensemble
    
    @staticmethod
    def create_self_correcting_llm(llm_client) -> SelfCorrectingLLM:
        return SelfCorrectingLLM(llm_client)

# ============================================================================
# 10. Example Usage
# ============================================================================

async def main():
    """Example usage of different LLM patterns"""
    
    # Mock LLM client (replace with actual client)
    class MockLLMClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    class MockResponse:
                        def __init__(self):
                            self.choices = [type('obj', (object,), {
                                'message': type('obj', (object,), {
                                    'content': "Mock response"
                                })()
                            })()]
                    return MockResponse()
    
    llm_client = MockLLMClient()
    
    # Example 1: Sequential LLM
    print("=== Sequential LLM Example ===")
    sequential = LLMUsageFactory.create_sequential_llm(llm_client)
    # Add steps and execute...
    
    # Example 2: LLM with Tools
    print("=== LLM with Tools Example ===")
    tool_llm = LLMUsageFactory.create_tool_llm(llm_client)
    # result = tool_llm.process_query("What's the stock price of AAPL?")
    
    # Example 3: Conversational LLM
    print("=== Conversational LLM Example ===")
    conv_llm = LLMUsageFactory.create_conversational_llm(llm_client)
    # response = conv_llm.chat("Hello, I'm learning Python")
    
    # Example 4: Streaming LLM
    print("=== Streaming LLM Example ===")
    streaming_llm = LLMUsageFactory.create_streaming_llm(llm_client)
    # async for chunk in streaming_llm.stream_response("Tell me about AI"):
    #     print(chunk, end="")
    
    print("All usage patterns demonstrated!")

if __name__ == "__main__":
    asyncio.run(main())
