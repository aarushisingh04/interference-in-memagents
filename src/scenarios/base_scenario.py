"""
Base Scenario Class

All scenarios inherit from this class.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional
from dataclasses import dataclass

from ..architectures.base import BaseMemory
from ..agents.base_agent import BaseAgent, AgentConfig


@dataclass
class ScenarioConfig:
    """Configuration for a scenario"""
    name: str
    description: str
    num_turns: int
    task_overlap: float  # 0.0 to 1.0
    num_agents: int


class BaseScenario(ABC):
    """
    Base class for all collaboration scenarios.
    
    Scenarios define:
    - The task structure
    - Agent configurations
    - Ground truth for evaluation
    - Turn-by-turn execution logic
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize scenario.
        
        Args:
            config: Scenario configuration dictionary
        """
        self.config = config
        self.agents: List[BaseAgent] = []
        self.ground_truth: Dict[str, Any] = {}
        self.results: Dict[str, Any] = {}
        
    @abstractmethod
    def setup(self, memory: BaseMemory) -> None:
        """
        Set up the scenario with agents and ground truth.
        
        Args:
            memory: Memory architecture to use
        """
        pass
    
    @abstractmethod
    def run_turn(self, turn: int) -> Dict[str, Any]:
        """
        Execute a single turn of the scenario.
        
        Args:
            turn: Current turn number
            
        Returns:
            Turn results dictionary
        """
        pass
    
    @abstractmethod
    def evaluate(self) -> Dict[str, Any]:
        """
        Evaluate scenario results against ground truth.
        
        Returns:
            Evaluation metrics dictionary
        """
        pass
    
    def run(self, memory: BaseMemory, num_turns: Optional[int] = None) -> Dict[str, Any]:
        """
        Run the complete scenario.
        
        Args:
            memory: Memory architecture to use
            num_turns: Override default number of turns
            
        Returns:
            Complete results dictionary
        """
        # Setup
        self.setup(memory)
        
        # Determine num_turns
        turns = num_turns or self.config.get('num_turns', 50)
        
        # Initialize results
        self.results = {
            'scenario_name': self.__class__.__name__,
            'num_turns': turns,
            'turn_results': [],
            'agent_ids': [a.config.agent_id for a in self.agents]
        }
        
        # Run turns
        for turn in range(turns):
            turn_result = self.run_turn(turn)
            self.results['turn_results'].append(turn_result)
            memory.increment_turn()
        
        # Evaluate
        evaluation = self.evaluate()
        self.results['evaluation'] = evaluation
        
        return self.results
    
    def get_agent_by_id(self, agent_id: str) -> Optional[BaseAgent]:
        """Get agent by ID"""
        for agent in self.agents:
            if agent.config.agent_id == agent_id:
                return agent
        return None
    
    def get_agent_specializations(self) -> Dict[str, str]:
        """Get mapping of agent ID to specialization"""
        return {
            agent.config.agent_id: agent.config.specialization
            for agent in self.agents
        }
