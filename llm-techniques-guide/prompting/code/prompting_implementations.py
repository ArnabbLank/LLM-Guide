"""
Prompting Techniques - Code Implementations
"""

import openai
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import json
import re
from collections import Counter
import asyncio
from dataclasses import dataclass

# ============================================================================
# 1. Basic Prompting Implementation
# ============================================================================

class BasicPrompter:
    def __init__(self, model_name: str = "gpt-3.5-turbo"):
        self.model = model_name
        self.client = openai.OpenAI()
    
    def zero_shot_prompt(self, task: str, input_text: str) -> str:
        """Zero-shot prompting implementation"""
        prompt = f"{task}: {input_text}"
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1
        )
        
        return response.choices[0].message.content
    
    def few_shot_prompt(self, task: str, examples: List[Dict], input_text: str) -> str:
        """Few-shot prompting with examples"""
        
        # Build prompt with examples
        prompt_parts = [task]
        
        for example in examples:
            prompt_parts.append(f"Input: {example['input']}")
            prompt_parts.append(f"Output: {example['output']}")
        
        prompt_parts.append(f"Input: {input_text}")
        prompt_parts.append("Output:")
        
        prompt = "\n\n".join(prompt_parts)
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1
        )
        
        return response.choices[0].message.content

# ============================================================================
# 2. Chain-of-Thought Implementation
# ============================================================================

class ChainOfThoughtPrompter:
    def __init__(self, model_name: str = "gpt-3.5-turbo"):
        self.model = model_name
        self.client = openai.OpenAI()
    
    def cot_prompt(self, problem: str, examples: List[Dict] = None) -> str:
        """Chain-of-thought prompting with step-by-step reasoning"""
        
        if examples:
            # Few-shot CoT
            prompt_parts = []
            for example in examples:
                prompt_parts.append(f"Q: {example['question']}")
                prompt_parts.append(f"A: {example['reasoning']}")
            
            prompt_parts.append(f"Q: {problem}")
            prompt_parts.append("A: Let me think step by step.")
        else:
            # Zero-shot CoT
            prompt_parts = [
                f"Q: {problem}",
                "A: Let me think step by step."
            ]
        
        prompt = "\n\n".join(prompt_parts)
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=500
        )
        
        return response.choices[0].message.content
    
    def extract_answer(self, cot_response: str) -> str:
        """Extract final answer from CoT reasoning"""
        
        # Look for common answer patterns
        patterns = [
            r"The answer is (.+?)\.?$",
            r"Therefore, (.+?)\.?$",
            r"So the answer is (.+?)\.?$",
            r"Final answer: (.+?)\.?$"
        ]
        
        for pattern in patterns:
            match = re.search(pattern, cot_response, re.IGNORECASE | re.MULTILINE)
            if match:
                return match.group(1).strip()
        
        # If no pattern matches, return last line
        lines = cot_response.strip().split('\n')
        return lines[-1] if lines else cot_response

# ============================================================================
# 3. Tree of Thoughts Implementation
# ============================================================================

@dataclass
class Thought:
    content: str
    score: float
    depth: int
    parent: Optional['Thought'] = None
    children: List['Thought'] = None
    
    def __post_init__(self):
        if self.children is None:
            self.children = []

class TreeOfThoughtsPrompter:
    def __init__(self, model_name: str = "gpt-4"):
        self.model = model_name
        self.client = openai.OpenAI()
    
    def generate_thoughts(self, problem: str, current_thought: str = "", num_thoughts: int = 3) -> List[str]:
        """Generate multiple thought branches"""
        
        prompt = f"""
        Problem: {problem}
        Current reasoning: {current_thought}
        
        Generate {num_thoughts} different ways to continue solving this problem.
        Each approach should be distinct and explore different possibilities.
        
        Format as:
        1. [First approach]
        2. [Second approach]
        3. [Third approach]
        """
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7
        )
        
        # Parse numbered thoughts
        content = response.choices[0].message.content
        thoughts = []
        
        for line in content.split('\n'):
            if re.match(r'^\d+\.', line.strip()):
                thought = re.sub(r'^\d+\.\s*', '', line.strip())
                thoughts.append(thought)
        
        return thoughts
    
    def evaluate_thought(self, problem: str, thought: str) -> float:
        """Evaluate the quality of a thought"""
        
        prompt = f"""
        Problem: {problem}
        Proposed reasoning step: {thought}
        
        Rate this reasoning step on a scale of 1-10 based on:
        - Logical soundness
        - Relevance to the problem
        - Likelihood to lead to correct solution
        - Clarity and coherence
        
        Provide only a number between 1 and 10.
        """
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=10
        )
        
        try:
            score = float(response.choices[0].message.content.strip())
            return max(1, min(10, score))  # Clamp between 1-10
        except ValueError:
            return 5.0  # Default score if parsing fails
    
    def solve_with_tot(self, problem: str, max_depth: int = 3, beam_width: int = 2) -> str:
        """Solve problem using Tree of Thoughts"""
        
        # Initialize root
        root = Thought(content="", score=0.0, depth=0)
        current_level = [root]
        
        for depth in range(max_depth):
            next_level = []
            
            for thought in current_level:
                # Generate new thoughts
                new_thoughts = self.generate_thoughts(problem, thought.content)
                
                for new_thought_content in new_thoughts:
                    # Create new thought node
                    full_content = thought.content + " " + new_thought_content if thought.content else new_thought_content
                    score = self.evaluate_thought(problem, full_content)
                    
                    new_thought = Thought(
                        content=full_content,
                        score=score,
                        depth=depth + 1,
                        parent=thought
                    )
                    
                    thought.children.append(new_thought)
                    next_level.append(new_thought)
            
            # Select top thoughts for next iteration
            next_level.sort(key=lambda x: x.score, reverse=True)
            current_level = next_level[:beam_width]
        
        # Return best final thought
        if current_level:
            best_thought = max(current_level, key=lambda x: x.score)
            return best_thought.content
        
        return "No solution found"

# ============================================================================
# 4. Self-Consistency Implementation
# ============================================================================

class SelfConsistencyPrompter:
    def __init__(self, model_name: str = "gpt-3.5-turbo"):
        self.model = model_name
        self.client = openai.OpenAI()
    
    def generate_multiple_reasoning(self, problem: str, num_samples: int = 5) -> List[str]:
        """Generate multiple reasoning paths for the same problem"""
        
        responses = []
        
        for _ in range(num_samples):
            prompt = f"""
            {problem}
            
            Let me think through this step by step.
            """
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,  # Higher temperature for diversity
                max_tokens=300
            )
            
            responses.append(response.choices[0].message.content)
        
        return responses
    
    def extract_answers(self, responses: List[str]) -> List[str]:
        """Extract final answers from multiple reasoning paths"""
        
        answers = []
        
        for response in responses:
            # Try to extract the final answer
            answer_patterns = [
                r"(?:the answer is|therefore|so|thus|hence)\s*:?\s*(.+?)(?:\.|$)",
                r"(?:answer|result|conclusion)\s*:?\s*(.+?)(?:\.|$)",
                r"(?:^|\n)([^.]+)\.?\s*$"  # Last sentence
            ]
            
            for pattern in answer_patterns:
                match = re.search(pattern, response, re.IGNORECASE | re.MULTILINE)
                if match:
                    answer = match.group(1).strip()
                    answers.append(answer)
                    break
            else:
                # If no pattern matches, use last non-empty line
                lines = [line.strip() for line in response.split('\n') if line.strip()]
                if lines:
                    answers.append(lines[-1])
        
        return answers
    
    def get_consensus_answer(self, problem: str, num_samples: int = 5) -> Tuple[str, float]:
        """Get consensus answer using self-consistency"""
        
        # Generate multiple reasoning paths
        responses = self.generate_multiple_reasoning(problem, num_samples)
        
        # Extract answers
        answers = self.extract_answers(responses)
        
        # Find most common answer
        answer_counts = Counter(answers)
        most_common = answer_counts.most_common(1)
        
        if most_common:
            consensus_answer = most_common[0][0]
            confidence = most_common[0][1] / len(answers)
            return consensus_answer, confidence
        
        return "No consensus found", 0.0

# ============================================================================
# 5. Program-Aided Language Model
# ============================================================================

class ProgramAidedPrompter:
    def __init__(self, model_name: str = "gpt-4"):
        self.model = model_name
        self.client = openai.OpenAI()
    
    def solve_with_code(self, problem: str) -> str:
        """Solve problem by generating and executing code"""
        
        prompt = f"""
        Solve this problem by writing Python code:
        
        {problem}
        
        Think through the problem, then write Python code to solve it.
        Format your response as:
        
        Reasoning: [Your reasoning]
        
        Code:
        ```python
        # Your code here
        ```
        
        Make sure the code is complete and executable.
        """
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1
        )
        
        content = response.choices[0].message.content
        
        # Extract code
        code_match = re.search(r'```python\n(.*?)\n```', content, re.DOTALL)
        if code_match:
            code = code_match.group(1)
            
            try:
                # Execute code safely (in production, use sandboxing)
                exec_globals = {}
                exec(code, exec_globals)
                
                # Try to find the result
                if 'result' in exec_globals:
                    result = exec_globals['result']
                    return f"{content}\n\nExecution Result: {result}"
                else:
                    return f"{content}\n\nCode executed successfully"
                    
            except Exception as e:
                return f"{content}\n\nExecution Error: {str(e)}"
        
        return content

# ============================================================================
# 6. RAG Implementation
# ============================================================================

class RAGPrompter:
    def __init__(self, model_name: str = "gpt-3.5-turbo"):
        self.model = model_name
        self.client = openai.OpenAI()
        self.knowledge_base = []  # Simplified knowledge base
    
    def add_documents(self, documents: List[str]):
        """Add documents to knowledge base"""
        self.knowledge_base.extend(documents)
    
    def retrieve_relevant_docs(self, query: str, top_k: int = 3) -> List[str]:
        """Simple retrieval based on keyword matching"""
        
        query_words = set(query.lower().split())
        doc_scores = []
        
        for doc in self.knowledge_base:
            doc_words = set(doc.lower().split())
            overlap = len(query_words.intersection(doc_words))
            doc_scores.append((doc, overlap))
        
        # Sort by relevance and return top-k
        doc_scores.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in doc_scores[:top_k]]
    
    def generate_with_context(self, query: str, context_docs: List[str]) -> str:
        """Generate response using retrieved context"""
        
        context = "\n\n".join([f"Document {i+1}: {doc}" for i, doc in enumerate(context_docs)])
        
        prompt = f"""
        Based on the following context documents, answer the question:
        
        Context:
        {context}
        
        Question: {query}
        
        Answer based on the provided context. If the context doesn't contain enough information, say so.
        """
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1
        )
        
        return response.choices[0].message.content
    
    def rag_query(self, query: str, top_k: int = 3) -> str:
        """Complete RAG pipeline"""
        
        # Retrieve relevant documents
        relevant_docs = self.retrieve_relevant_docs(query, top_k)
        
        # Generate response with context
        return self.generate_with_context(query, relevant_docs)

# ============================================================================
# 7. Role-Based Prompting
# ============================================================================

class RoleBasedPrompter:
    def __init__(self, model_name: str = "gpt-3.5-turbo"):
        self.model = model_name
        self.client = openai.OpenAI()
    
    def create_role_prompt(self, role: str, task: str, input_data: str, 
                          constraints: List[str] = None) -> str:
        """Create a role-based prompt"""
        
        prompt_parts = [
            f"You are {role}.",
            f"Your task is to {task}.",
        ]
        
        if constraints:
            prompt_parts.append("Constraints:")
            for constraint in constraints:
                prompt_parts.append(f"- {constraint}")
        
        prompt_parts.extend([
            "",
            f"Input: {input_data}",
            "Response:"
        ])
        
        return "\n".join(prompt_parts)
    
    def role_based_response(self, role: str, task: str, input_data: str, 
                           constraints: List[str] = None) -> str:
        """Generate response using role-based prompting"""
        
        prompt = self.create_role_prompt(role, task, input_data, constraints)
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3
        )
        
        return response.choices[0].message.content

# ============================================================================
# 8. Prompt Chaining
# ============================================================================

class PromptChainer:
    def __init__(self, model_name: str = "gpt-3.5-turbo"):
        self.model = model_name
        self.client = openai.OpenAI()
        self.chain_history = []
    
    def add_step(self, prompt_template: str, input_key: str = "input", 
                 output_key: str = "output") -> 'PromptChainer':
        """Add a step to the prompt chain"""
        
        self.chain_history.append({
            "template": prompt_template,
            "input_key": input_key,
            "output_key": output_key
        })
        
        return self
    
    def execute_chain(self, initial_input: str) -> Dict[str, str]:
        """Execute the complete prompt chain"""
        
        results = {"input": initial_input}
        
        for i, step in enumerate(self.chain_history):
            # Get input for this step
            input_value = results.get(step["input_key"], "")
            
            # Format prompt with current input
            prompt = step["template"].format(input=input_value, **results)
            
            # Generate response
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1
            )
            
            # Store result
            output = response.choices[0].message.content
            results[step["output_key"]] = output
            results[f"step_{i+1}_output"] = output
        
        return results

# ============================================================================
# 9. Meta-Prompting
# ============================================================================

class MetaPrompter:
    def __init__(self, model_name: str = "gpt-4"):
        self.model = model_name
        self.client = openai.OpenAI()
    
    def generate_prompt_variations(self, task_description: str, 
                                 current_prompt: str, 
                                 performance_issues: str = None) -> List[str]:
        """Generate improved prompt variations"""
        
        meta_prompt = f"""
        Task: {task_description}
        Current prompt: "{current_prompt}"
        {f"Performance issues: {performance_issues}" if performance_issues else ""}
        
        Generate 3 improved versions of this prompt that might perform better.
        Consider:
        1. Adding examples or context
        2. Clarifying instructions
        3. Specifying output format
        4. Including constraints or guidelines
        
        Format as:
        Version 1: [improved prompt]
        Version 2: [improved prompt]  
        Version 3: [improved prompt]
        """
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": meta_prompt}],
            temperature=0.7
        )
        
        content = response.choices[0].message.content
        
        # Extract versions
        versions = []
        for line in content.split('\n'):
            if re.match(r'^Version \d+:', line):
                version = re.sub(r'^Version \d+:\s*', '', line)
                versions.append(version)
        
        return versions
    
    def optimize_prompt(self, task_description: str, initial_prompt: str, 
                       test_cases: List[Dict], max_iterations: int = 3) -> str:
        """Iteratively optimize a prompt using test cases"""
        
        current_prompt = initial_prompt
        best_score = 0
        
        for iteration in range(max_iterations):
            # Generate variations
            variations = self.generate_prompt_variations(task_description, current_prompt)
            variations.append(current_prompt)  # Include current prompt
            
            # Test each variation
            best_prompt = current_prompt
            
            for prompt in variations:
                score = self.evaluate_prompt(prompt, test_cases)
                if score > best_score:
                    best_score = score
                    best_prompt = prompt
            
            current_prompt = best_prompt
        
        return current_prompt
    
    def evaluate_prompt(self, prompt: str, test_cases: List[Dict]) -> float:
        """Evaluate prompt performance on test cases"""
        
        correct = 0
        total = len(test_cases)
        
        for test_case in test_cases:
            # Format prompt with test input
            formatted_prompt = prompt.format(input=test_case["input"])
            
            # Generate response
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": formatted_prompt}],
                temperature=0.1
            )
            
            output = response.choices[0].message.content.strip().lower()
            expected = test_case["expected"].strip().lower()
            
            if output == expected:
                correct += 1
        
        return correct / total if total > 0 else 0

# ============================================================================
# 10. Usage Examples
# ============================================================================

def main():
    """Example usage of different prompting techniques"""
    
    # Basic prompting
    basic = BasicPrompter()
    
    # Few-shot example
    examples = [
        {"input": "I love this movie!", "output": "positive"},
        {"input": "This is terrible.", "output": "negative"}
    ]
    
    result = basic.few_shot_prompt(
        "Classify sentiment", 
        examples, 
        "The film was okay."
    )
    print("Few-shot result:", result)
    
    # Chain of thought
    cot = ChainOfThoughtPrompter()
    math_examples = [{
        "question": "Sarah has 5 apples. She gives 2 to her friend. How many does she have left?",
        "reasoning": "Sarah starts with 5 apples. She gives away 2 apples. 5 - 2 = 3. She has 3 apples left."
    }]
    
    cot_result = cot.cot_prompt(
        "Tom has 8 cookies. He eats 3 and gives 2 to his sister. How many cookies does Tom have now?",
        math_examples
    )
    print("CoT result:", cot_result)
    
    # Self-consistency
    sc = SelfConsistencyPrompter()
    consensus, confidence = sc.get_consensus_answer(
        "If all roses are flowers and all flowers need water, do roses need water?"
    )
    print(f"Consensus: {consensus} (confidence: {confidence:.2f})")

if __name__ == "__main__":
    main()
