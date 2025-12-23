"""
Agent Systems and LangGraph - Code Implementations
"""

import asyncio
from typing import Dict, List, Any, Optional, TypedDict, Callable
from dataclasses import dataclass
from enum import Enum
import json
from datetime import datetime
import uuid

# ============================================================================
# 1. Basic Agent Implementation
# ============================================================================

class AgentAction:
    def __init__(self, tool: str, tool_input: str, log: str):
        self.tool = tool
        self.tool_input = tool_input
        self.log = log

class AgentFinish:
    def __init__(self, return_values: Dict[str, Any], log: str):
        self.return_values = return_values
        self.log = log

class BaseAgent:
    def __init__(self, llm, tools: List[Callable]):
        self.llm = llm
        self.tools = {tool.__name__: tool for tool in tools}
        self.memory = []
    
    def plan(self, intermediate_steps: List, **kwargs) -> AgentAction | AgentFinish:
        """Plan next action based on current state"""
        
        # Build prompt with current context
        prompt = self._build_prompt(intermediate_steps, **kwargs)
        
        # Get LLM response
        response = self.llm.invoke(prompt)
        
        # Parse response to determine action
        return self._parse_response(response)
    
    def _build_prompt(self, intermediate_steps: List, **kwargs) -> str:
        """Build prompt for the agent"""
        
        prompt_parts = [
            "You are a helpful assistant that can use tools to answer questions.",
            f"Available tools: {list(self.tools.keys())}",
            "",
            "Use the following format:",
            "Thought: I need to think about what to do",
            "Action: tool_name",
            "Action Input: input for the tool",
            "Observation: result from the tool",
            "... (repeat Thought/Action/Action Input/Observation as needed)",
            "Thought: I now know the final answer",
            "Final Answer: [your final answer]",
            "",
            f"Question: {kwargs.get('input', '')}",
        ]
        
        # Add intermediate steps
        for action, observation in intermediate_steps:
            prompt_parts.extend([
                f"Thought: {action.log}",
                f"Action: {action.tool}",
                f"Action Input: {action.tool_input}",
                f"Observation: {observation}"
            ])
        
        prompt_parts.append("Thought:")
        
        return "\n".join(prompt_parts)
    
    def _parse_response(self, response: str) -> AgentAction | AgentFinish:
        """Parse LLM response to extract action or final answer"""
        
        if "Final Answer:" in response:
            answer = response.split("Final Answer:")[-1].strip()
            return AgentFinish({"output": answer}, response)
        
        # Extract action and input
        lines = response.strip().split('\n')
        action_line = None
        input_line = None
        
        for line in lines:
            if line.startswith("Action:"):
                action_line = line.replace("Action:", "").strip()
            elif line.startswith("Action Input:"):
                input_line = line.replace("Action Input:", "").strip()
        
        if action_line and input_line:
            return AgentAction(action_line, input_line, response)
        
        # Default action if parsing fails
        return AgentAction("search", response, response)

# ============================================================================
# 2. ReAct Agent Implementation
# ============================================================================

class ReActAgent(BaseAgent):
    def __init__(self, llm, tools: List[Callable], max_iterations: int = 10):
        super().__init__(llm, tools)
        self.max_iterations = max_iterations
    
    def run(self, input_text: str) -> str:
        """Run the ReAct agent loop"""
        
        intermediate_steps = []
        
        for i in range(self.max_iterations):
            # Plan next action
            action = self.plan(intermediate_steps, input=input_text)
            
            # Check if we're done
            if isinstance(action, AgentFinish):
                return action.return_values["output"]
            
            # Execute action
            if action.tool in self.tools:
                try:
                    observation = self.tools[action.tool](action.tool_input)
                except Exception as e:
                    observation = f"Error: {str(e)}"
            else:
                observation = f"Tool {action.tool} not found"
            
            # Add to intermediate steps
            intermediate_steps.append((action, observation))
        
        return "Max iterations reached without finding answer"

# ============================================================================
# 3. LangGraph Implementation
# ============================================================================

class GraphState(TypedDict):
    messages: List[str]
    current_step: str
    data: Dict[str, Any]
    completed: bool

class LangGraphNode:
    def __init__(self, name: str, func: Callable):
        self.name = name
        self.func = func
    
    def __call__(self, state: GraphState) -> GraphState:
        return self.func(state)

class LangGraph:
    def __init__(self):
        self.nodes = {}
        self.edges = {}
        self.conditional_edges = {}
        self.entry_point = None
        self.finish_points = set()
    
    def add_node(self, name: str, func: Callable):
        """Add a node to the graph"""
        self.nodes[name] = LangGraphNode(name, func)
    
    def add_edge(self, from_node: str, to_node: str):
        """Add a direct edge between nodes"""
        if from_node not in self.edges:
            self.edges[from_node] = []
        self.edges[from_node].append(to_node)
    
    def add_conditional_edges(self, from_node: str, condition_func: Callable, 
                            edge_mapping: Dict[str, str]):
        """Add conditional edges based on state"""
        self.conditional_edges[from_node] = {
            'condition': condition_func,
            'mapping': edge_mapping
        }
    
    def set_entry_point(self, node_name: str):
        """Set the entry point of the graph"""
        self.entry_point = node_name
    
    def set_finish_point(self, node_name: str):
        """Mark a node as a finish point"""
        self.finish_points.add(node_name)
    
    def invoke(self, initial_state: GraphState) -> GraphState:
        """Execute the graph"""
        
        current_node = self.entry_point
        state = initial_state.copy()
        
        while current_node and current_node not in self.finish_points:
            # Execute current node
            state = self.nodes[current_node](state)
            
            # Determine next node
            next_node = None
            
            # Check conditional edges first
            if current_node in self.conditional_edges:
                condition_info = self.conditional_edges[current_node]
                condition_result = condition_info['condition'](state)
                next_node = condition_info['mapping'].get(condition_result)
            
            # Check direct edges
            elif current_node in self.edges:
                next_node = self.edges[current_node][0]  # Take first edge
            
            current_node = next_node
        
        # Execute finish node if reached
        if current_node in self.finish_points:
            state = self.nodes[current_node](state)
        
        return state

# ============================================================================
# 4. Multi-Agent System
# ============================================================================

class Message:
    def __init__(self, sender: str, receiver: str, content: Any, msg_type: str = "info"):
        self.id = str(uuid.uuid4())
        self.sender = sender
        self.receiver = receiver
        self.content = content
        self.msg_type = msg_type
        self.timestamp = datetime.now()

class Agent:
    def __init__(self, name: str, llm, tools: List[Callable] = None):
        self.name = name
        self.llm = llm
        self.tools = tools or []
        self.inbox = []
        self.memory = []
    
    def receive_message(self, message: Message):
        """Receive a message from another agent"""
        self.inbox.append(message)
    
    def send_message(self, receiver: str, content: Any, msg_type: str = "info") -> Message:
        """Send a message to another agent"""
        message = Message(self.name, receiver, content, msg_type)
        return message
    
    def process_messages(self) -> List[Message]:
        """Process all messages in inbox"""
        responses = []
        
        for message in self.inbox:
            response = self._handle_message(message)
            if response:
                responses.append(response)
        
        self.inbox.clear()
        return responses
    
    def _handle_message(self, message: Message) -> Optional[Message]:
        """Handle a single message"""
        
        # Add message to memory
        self.memory.append(f"Received from {message.sender}: {message.content}")
        
        # Generate response using LLM
        prompt = f"""
        You are {self.name}. You received this message:
        From: {message.sender}
        Content: {message.content}
        Type: {message.msg_type}
        
        Based on your role and the message, provide an appropriate response.
        If no response is needed, return "NO_RESPONSE".
        """
        
        response_content = self.llm.invoke(prompt)
        
        if response_content.strip() != "NO_RESPONSE":
            return self.send_message(message.sender, response_content, "response")
        
        return None

class MultiAgentSystem:
    def __init__(self):
        self.agents = {}
        self.message_queue = []
    
    def add_agent(self, agent: Agent):
        """Add an agent to the system"""
        self.agents[agent.name] = agent
    
    def send_message(self, sender: str, receiver: str, content: Any, msg_type: str = "info"):
        """Send a message between agents"""
        if sender in self.agents and receiver in self.agents:
            message = self.agents[sender].send_message(receiver, content, msg_type)
            self.agents[receiver].receive_message(message)
            self.message_queue.append(message)
    
    def broadcast_message(self, sender: str, content: Any, msg_type: str = "broadcast"):
        """Broadcast a message to all agents"""
        for agent_name in self.agents:
            if agent_name != sender:
                self.send_message(sender, agent_name, content, msg_type)
    
    def step(self) -> List[Message]:
        """Process one step of the multi-agent system"""
        all_responses = []
        
        for agent in self.agents.values():
            responses = agent.process_messages()
            all_responses.extend(responses)
            
            # Deliver responses
            for response in responses:
                if response.receiver in self.agents:
                    self.agents[response.receiver].receive_message(response)
        
        return all_responses
    
    def run(self, steps: int = 10) -> List[Message]:
        """Run the multi-agent system for specified steps"""
        all_messages = []
        
        for _ in range(steps):
            step_messages = self.step()
            all_messages.extend(step_messages)
            
            # Stop if no new messages
            if not step_messages:
                break
        
        return all_messages

# ============================================================================
# 5. Planning Agent
# ============================================================================

@dataclass
class Task:
    id: str
    description: str
    dependencies: List[str]
    estimated_time: int
    status: str = "pending"  # pending, in_progress, completed, failed

class PlanningAgent:
    def __init__(self, llm):
        self.llm = llm
        self.tasks = {}
        self.execution_order = []
    
    def create_plan(self, goal: str) -> List[Task]:
        """Create a plan to achieve the goal"""
        
        prompt = f"""
        Create a detailed plan to achieve this goal: {goal}
        
        Break it down into specific, actionable tasks.
        For each task, provide:
        1. A clear description
        2. Dependencies (which tasks must be completed first)
        3. Estimated time in minutes
        
        Format as JSON:
        {{
            "tasks": [
                {{
                    "id": "task_1",
                    "description": "Task description",
                    "dependencies": [],
                    "estimated_time": 30
                }}
            ]
        }}
        """
        
        response = self.llm.invoke(prompt)
        
        try:
            plan_data = json.loads(response)
            tasks = []
            
            for task_data in plan_data["tasks"]:
                task = Task(
                    id=task_data["id"],
                    description=task_data["description"],
                    dependencies=task_data["dependencies"],
                    estimated_time=task_data["estimated_time"]
                )
                tasks.append(task)
                self.tasks[task.id] = task
            
            # Determine execution order
            self.execution_order = self._topological_sort(tasks)
            
            return tasks
            
        except json.JSONDecodeError:
            return []
    
    def _topological_sort(self, tasks: List[Task]) -> List[str]:
        """Sort tasks based on dependencies"""
        
        # Build dependency graph
        graph = {task.id: task.dependencies for task in tasks}
        
        # Kahn's algorithm for topological sorting
        in_degree = {task_id: 0 for task_id in graph}
        
        for task_id in graph:
            for dep in graph[task_id]:
                if dep in in_degree:
                    in_degree[task_id] += 1
        
        queue = [task_id for task_id, degree in in_degree.items() if degree == 0]
        result = []
        
        while queue:
            current = queue.pop(0)
            result.append(current)
            
            # Update in-degrees
            for task_id in graph:
                if current in graph[task_id]:
                    in_degree[task_id] -= 1
                    if in_degree[task_id] == 0:
                        queue.append(task_id)
        
        return result
    
    def execute_plan(self, executor_func: Callable[[Task], bool]) -> Dict[str, str]:
        """Execute the plan using the provided executor function"""
        
        results = {}
        
        for task_id in self.execution_order:
            task = self.tasks[task_id]
            
            # Check if dependencies are completed
            deps_completed = all(
                self.tasks[dep_id].status == "completed" 
                for dep_id in task.dependencies 
                if dep_id in self.tasks
            )
            
            if not deps_completed:
                task.status = "failed"
                results[task_id] = "Dependencies not met"
                continue
            
            # Execute task
            task.status = "in_progress"
            
            try:
                success = executor_func(task)
                task.status = "completed" if success else "failed"
                results[task_id] = "Success" if success else "Failed"
            except Exception as e:
                task.status = "failed"
                results[task_id] = f"Error: {str(e)}"
        
        return results

# ============================================================================
# 6. Memory-Enhanced Agent
# ============================================================================

class Memory:
    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self.short_term = []
        self.long_term = {}
        self.episodic = []
    
    def add_short_term(self, item: str):
        """Add to short-term memory"""
        self.short_term.append(item)
        if len(self.short_term) > self.max_size:
            # Move oldest to long-term
            old_item = self.short_term.pop(0)
            self._consolidate_to_long_term(old_item)
    
    def add_long_term(self, key: str, value: Any):
        """Add to long-term memory"""
        self.long_term[key] = value
    
    def add_episodic(self, episode: Dict[str, Any]):
        """Add episodic memory"""
        episode["timestamp"] = datetime.now()
        self.episodic.append(episode)
    
    def retrieve_relevant(self, query: str, top_k: int = 5) -> List[str]:
        """Retrieve relevant memories"""
        
        # Simple keyword matching (in production, use embeddings)
        query_words = set(query.lower().split())
        
        relevant = []
        
        # Check short-term memory
        for item in self.short_term:
            item_words = set(item.lower().split())
            overlap = len(query_words.intersection(item_words))
            if overlap > 0:
                relevant.append((item, overlap))
        
        # Check long-term memory
        for key, value in self.long_term.items():
            key_words = set(key.lower().split())
            overlap = len(query_words.intersection(key_words))
            if overlap > 0:
                relevant.append((f"{key}: {value}", overlap))
        
        # Sort by relevance and return top-k
        relevant.sort(key=lambda x: x[1], reverse=True)
        return [item for item, _ in relevant[:top_k]]
    
    def _consolidate_to_long_term(self, item: str):
        """Consolidate short-term memory to long-term"""
        # Simple consolidation (extract key concepts)
        words = item.split()
        if len(words) > 3:
            key = " ".join(words[:3])
            self.long_term[key] = item

class MemoryEnhancedAgent(BaseAgent):
    def __init__(self, llm, tools: List[Callable]):
        super().__init__(llm, tools)
        self.memory = Memory()
    
    def process_input(self, input_text: str) -> str:
        """Process input with memory enhancement"""
        
        # Retrieve relevant memories
        relevant_memories = self.memory.retrieve_relevant(input_text)
        
        # Build enhanced prompt
        prompt_parts = [
            f"Input: {input_text}",
            "",
            "Relevant memories:"
        ]
        
        for memory in relevant_memories:
            prompt_parts.append(f"- {memory}")
        
        prompt_parts.extend([
            "",
            "Based on the input and relevant memories, provide a response:"
        ])
        
        prompt = "\n".join(prompt_parts)
        response = self.llm.invoke(prompt)
        
        # Store interaction in memory
        self.memory.add_short_term(f"Q: {input_text} A: {response}")
        self.memory.add_episodic({
            "input": input_text,
            "output": response,
            "memories_used": relevant_memories
        })
        
        return response

# ============================================================================
# 7. Tool Integration Framework
# ============================================================================

class Tool:
    def __init__(self, name: str, description: str, func: Callable, 
                 input_schema: Dict[str, Any] = None):
        self.name = name
        self.description = description
        self.func = func
        self.input_schema = input_schema or {}
    
    def __call__(self, *args, **kwargs):
        return self.func(*args, **kwargs)

class ToolRegistry:
    def __init__(self):
        self.tools = {}
    
    def register(self, tool: Tool):
        """Register a tool"""
        self.tools[tool.name] = tool
    
    def get_tool(self, name: str) -> Optional[Tool]:
        """Get a tool by name"""
        return self.tools.get(name)
    
    def list_tools(self) -> List[str]:
        """List all available tools"""
        return list(self.tools.keys())
    
    def get_tool_descriptions(self) -> str:
        """Get descriptions of all tools"""
        descriptions = []
        for tool in self.tools.values():
            descriptions.append(f"{tool.name}: {tool.description}")
        return "\n".join(descriptions)

# Example tools
def web_search(query: str) -> str:
    """Search the web for information"""
    return f"Search results for: {query}"

def calculator(expression: str) -> str:
    """Calculate mathematical expressions"""
    try:
        result = eval(expression)  # In production, use safe evaluation
        return str(result)
    except Exception as e:
        return f"Error: {str(e)}"

def file_reader(filepath: str) -> str:
    """Read contents of a file"""
    try:
        with open(filepath, 'r') as f:
            return f.read()
    except Exception as e:
        return f"Error reading file: {str(e)}"

# ============================================================================
# 8. Example Usage
# ============================================================================

def main():
    """Example usage of agent systems"""
    
    # Mock LLM for demonstration
    class MockLLM:
        def invoke(self, prompt: str) -> str:
            # Simple mock responses
            if "search" in prompt.lower():
                return "Action: web_search\nAction Input: quantum computing"
            elif "calculate" in prompt.lower():
                return "Action: calculator\nAction Input: 2 + 2"
            else:
                return "Final Answer: I've processed your request."
    
    llm = MockLLM()
    
    # Create tools
    tools = [web_search, calculator, file_reader]
    
    # Example 1: Basic ReAct Agent
    print("=== ReAct Agent Example ===")
    react_agent = ReActAgent(llm, tools)
    result = react_agent.run("What is 2 + 2?")
    print(f"Result: {result}")
    
    # Example 2: LangGraph
    print("\n=== LangGraph Example ===")
    
    def start_node(state: GraphState) -> GraphState:
        state["current_step"] = "started"
        state["messages"].append("Workflow started")
        return state
    
    def process_node(state: GraphState) -> GraphState:
        state["current_step"] = "processing"
        state["messages"].append("Processing data")
        return state
    
    def end_node(state: GraphState) -> GraphState:
        state["current_step"] = "completed"
        state["completed"] = True
        state["messages"].append("Workflow completed")
        return state
    
    def should_continue(state: GraphState) -> str:
        return "end" if len(state["messages"]) > 2 else "process"
    
    # Build graph
    graph = LangGraph()
    graph.add_node("start", start_node)
    graph.add_node("process", process_node)
    graph.add_node("end", end_node)
    
    graph.set_entry_point("start")
    graph.add_edge("start", "process")
    graph.add_conditional_edges("process", should_continue, {
        "process": "process",
        "end": "end"
    })
    graph.set_finish_point("end")
    
    # Execute graph
    initial_state = GraphState(
        messages=[],
        current_step="",
        data={},
        completed=False
    )
    
    final_state = graph.invoke(initial_state)
    print(f"Final state: {final_state}")
    
    # Example 3: Multi-Agent System
    print("\n=== Multi-Agent System Example ===")
    
    mas = MultiAgentSystem()
    
    agent1 = Agent("Alice", llm)
    agent2 = Agent("Bob", llm)
    
    mas.add_agent(agent1)
    mas.add_agent(agent2)
    
    # Send initial message
    mas.send_message("Alice", "Bob", "Hello Bob, how are you?")
    
    # Run system
    messages = mas.run(steps=3)
    print(f"Messages exchanged: {len(messages)}")

if __name__ == "__main__":
    main()
