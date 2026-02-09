"""
Base Agent Class

All specialized agents inherit from this.
"""

from typing import Dict, List, Any, Optional
from dataclasses import dataclass

from ..architectures.base import BaseMemory, Memory
from ..utils.llm_client import GeminiClient, Message


@dataclass
class AgentConfig:
    """Configuration for an agent"""
    agent_id: str
    role: str
    system_prompt: str
    specialization: Optional[str] = None
    temperature: float = 0.7
    max_tokens: int = 1024


class BaseAgent:
    """
    Base class for all agents.
    
    Agents interact with tasks using memory systems.
    """
    
    def __init__(
        self,
        config: AgentConfig,
        memory: BaseMemory,
        llm_client: Optional[GeminiClient] = None
    ):
        """
        Initialize agent.
        
        Args:
            config: Agent configuration
            memory: Memory architecture to use
            llm_client: LLM client (creates new if not provided)
        """
        self.config = config
        self.memory = memory
        self.llm_client = llm_client or GeminiClient()
        
        self.conversation_history: List[Message] = []
        self.actions_taken = []
    
    def act(
        self,
        task_input: str,
        context: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Take an action on a task.
        
        Args:
            task_input: Current task description/input
            context: Optional additional context
            
        Returns:
            Agent's response/action
        """
        # Retrieve relevant memories
        memories = self.memory.read(
            query=task_input,
            agent_id=self.config.agent_id,
            top_k=5
        )
        
        # Format memories for prompt
        memory_context = self._format_memories(memories)
        
        # Build prompt
        prompt = self._build_prompt(task_input, memory_context, context)
        
        # Generate response
        response = self.llm_client.generate(
            prompt=prompt,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            system_instruction=self.config.system_prompt
        )
        
        # Store important information in memory
        self._update_memory(task_input, response, context)
        
        # Log action
        self.actions_taken.append({
            'turn': self.memory.turn_counter,
            'task_input': task_input,
            'response': response,
            'memories_used': len(memories)
        })
        
        return response
    
    def _format_memories(self, memories: List[Memory]) -> str:
        """Format memories for inclusion in prompt"""
        if not memories:
            return "No relevant memories found."
        
        formatted = "Relevant memories:\n"
        for i, mem in enumerate(memories, 1):
            source = f"[{mem.agent_id}]" if mem.agent_id != self.config.agent_id else "[You]"
            formatted += f"{i}. {source} {mem.content}\n"
        
        return formatted
    
    def _build_prompt(
        self,
        task_input: str,
        memory_context: str,
        additional_context: Optional[Dict[str, Any]] = None
    ) -> str:
        """Build the full prompt for the LLM"""
        prompt = f"""You are {self.config.role}.

{memory_context}

Current Task:
{task_input}
"""
        
        if additional_context:
            prompt += f"\nAdditional Context:\n{additional_context}\n"
        
        prompt += "\nYour response:"
        
        return prompt
    
    def _update_memory(
        self,
        task_input: str,
        response: str,
        context: Optional[Dict[str, Any]] = None
    ):
        """
        Update memory with important information.
        
        Override this in subclasses for specialized memory updates.
        """
        # Extract key information from response
        # In practice, you might use LLM to extract structured info
        
        # Store the response as a memory
        self.memory.write(
            content=f"Task: {task_input[:100]}... Response: {response[:200]}...",
            agent_id=self.config.agent_id,
            domain=self.config.specialization,
            metadata={
                'turn': self.memory.turn_counter,
                'task_type': context.get('task_type') if context else 'general'
            }
        )
    
    def get_state(self) -> Dict[str, Any]:
        """Get current agent state"""
        return {
            'agent_id': self.config.agent_id,
            'role': self.config.role,
            'specialization': self.config.specialization,
            'num_actions': len(self.actions_taken),
            'actions_taken': self.actions_taken
        }
    
    def reset(self):
        """Reset agent state (keeps config and memory)"""
        self.conversation_history = []
        self.actions_taken = []


class DebuggingAgent(BaseAgent):
    """
    Specialized agent for debugging tasks.
    """
    
    def _update_memory(
        self,
        task_input: str,
        response: str,
        context: Optional[Dict[str, Any]] = None
    ):
        """Store bug findings and solutions"""
        # Check if this was a bug fix
        if 'bug' in task_input.lower() or context and context.get('task_type') == 'debug':
            # Extract bug and solution
            bug_info = f"Bug: {task_input[:200]}"
            solution_info = f"Solution: {response[:300]}"
            
            self.memory.write(
                content=f"{bug_info} | {solution_info}",
                agent_id=self.config.agent_id,
                domain=self.config.specialization,  # 'backend' or 'frontend'
                metadata={
                    'type': 'bug_fix',
                    'turn': self.memory.turn_counter
                }
            )


class SupportAgent(BaseAgent):
    """
    Specialized agent for customer support tasks.
    """
    
    def _update_memory(
        self,
        task_input: str,
        response: str,
        context: Optional[Dict[str, Any]] = None
    ):
        """Store ticket resolutions and policies"""
        # Check if this was a ticket resolution
        if context and context.get('task_type') == 'ticket':
            ticket_id = context.get('ticket_id', 'unknown')
            category = context.get('category', 'general')
            
            self.memory.write(
                content=f"Ticket #{ticket_id}: {task_input[:150]} | Resolution: {response[:250]}",
                agent_id=self.config.agent_id,
                domain=self.config.specialization,  # 'technical' or 'billing'
                metadata={
                    'type': 'ticket_resolution',
                    'ticket_id': ticket_id,
                    'category': category,
                    'turn': self.memory.turn_counter
                }
            )


class ResearchAgent(BaseAgent):
    """
    Specialized agent for research tasks.
    """
    
    def _update_memory(
        self,
        task_input: str,
        response: str,
        context: Optional[Dict[str, Any]] = None
    ):
        """Store research findings and facts"""
        # Extract facts from response
        # In practice, use LLM to structure this
        
        self.memory.write(
            content=f"Research on: {task_input[:100]} | Findings: {response[:300]}",
            agent_id=self.config.agent_id,
            domain=self.config.specialization,  # 'efficiency', 'architecture', 'applications'
            metadata={
                'type': 'research_finding',
                'topic': context.get('topic') if context else 'general',
                'turn': self.memory.turn_counter
            }
        )