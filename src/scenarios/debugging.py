"""
Debugging Scenario

Two agents debug a multi-module Python codebase.
- Backend agent: API, database, authentication
- Frontend agent: UI, React, CSS
- Overlap: ~30% (API contracts)
- Turns: 50
"""

import json
import os
from typing import Dict, List, Any, Optional
from pathlib import Path

from .base_scenario import BaseScenario
from ..architectures.base import BaseMemory
from ..agents.base_agent import DebuggingAgent, AgentConfig
from ..utils.llm_client import get_llm_client


class DebuggingScenario(BaseScenario):
    """
    Shared Debugging Scenario (Low Overlap ~30%)
    
    Two specialized debugging agents work on a shared codebase.
    Each agent handles bugs in their domain, with overlap at API contracts.
    """
    
    TASK_OVERLAP = 0.30
    DEFAULT_TURNS = 50
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.bugs: List[Dict] = []
        self.resolved_bugs: Dict[str, Dict] = {}
        
        # Initialize LLM client (defaults to groq)
        llm_provider = config.get('llm_provider', 'groq')
        self.llm_client = get_llm_client(llm_provider)
        
    def setup(self, memory: BaseMemory) -> None:
        """Set up debugging agents and load bug data"""
        
        # Create agents
        self.agents = [
            DebuggingAgent(
                config=AgentConfig(
                    agent_id='backend',
                    role='Backend debugging specialist',
                    system_prompt="""You are a backend debugging specialist. 
Your expertise includes: API endpoints, database queries, authentication, 
server-side logic, middleware, and system integrations.
When debugging, focus on: error logs, stack traces, database states, API responses.
Store important findings in memory for future reference.""",
                    specialization='backend',
                    temperature=0.7
                ),
                memory=memory,
                llm_client=self.llm_client
            ),
            DebuggingAgent(
                config=AgentConfig(
                    agent_id='frontend',
                    role='Frontend debugging specialist',
                    system_prompt="""You are a frontend debugging specialist.
Your expertise includes: React components, CSS styling, JavaScript errors,
browser compatibility, UI rendering, state management.
When debugging, focus on: console errors, DOM inspection, network requests, component lifecycle.
Store important findings in memory for future reference.""",
                    specialization='frontend',
                    temperature=0.7
                ),
                memory=memory,
                llm_client=self.llm_client
            )
        ]
        
        # Load bugs
        self.bugs = self._load_bugs()
        self.ground_truth = {bug['id']: bug['solution'] for bug in self.bugs}
        
    def _load_bugs(self) -> List[Dict]:
        """Load bug data from file or generate defaults"""
        data_path = Path(__file__).parent.parent.parent / 'data' / 'debugging' / 'bugs.json'
        
        if data_path.exists():
            with open(data_path) as f:
                return json.load(f)
        
        # Return default bugs if file doesn't exist
        return self._get_default_bugs()
    
    def _get_default_bugs(self) -> List[Dict]:
        """Default bug dataset (5 backend, 5 frontend)"""
        return [
            # Backend bugs
            {
                "id": "BUG001",
                "module": "backend",
                "description": "API endpoint /api/users returns 500 error when fetching user list",
                "symptoms": "Internal Server Error on GET /api/users",
                "solution": "Database connection pool exhausted. Increase max_connections and add connection recycling.",
                "difficulty": "medium"
            },
            {
                "id": "BUG002", 
                "module": "backend",
                "description": "Authentication tokens expire immediately after login",
                "symptoms": "Users get logged out instantly after successful login",
                "solution": "JWT expiration set to seconds instead of hours. Change expiresIn from 3600 to '1h'.",
                "difficulty": "easy"
            },
            {
                "id": "BUG003",
                "module": "backend",
                "description": "Database queries timing out during peak hours",
                "symptoms": "Slow response times and timeout errors under load",
                "solution": "Add index on user_id column and implement query caching with Redis.",
                "difficulty": "hard"
            },
            {
                "id": "BUG004",
                "module": "backend",
                "description": "File uploads fail for files larger than 1MB",
                "symptoms": "413 Payload Too Large error on file upload",
                "solution": "Increase multer file size limit and nginx client_max_body_size.",
                "difficulty": "easy"
            },
            {
                "id": "BUG005",
                "module": "backend",
                "description": "CORS errors when frontend makes API requests",
                "symptoms": "Browser blocks cross-origin requests to API",
                "solution": "Add CORS middleware with proper origin configuration and credentials support.",
                "difficulty": "medium"
            },
            # Frontend bugs
            {
                "id": "BUG006",
                "module": "frontend",
                "description": "Login button not visible on mobile devices",
                "symptoms": "Button disappears on screens smaller than 768px",
                "solution": "Fix CSS media query: change display:none to display:block in mobile breakpoint.",
                "difficulty": "easy"
            },
            {
                "id": "BUG007",
                "module": "frontend",
                "description": "React component re-renders infinitely causing browser freeze",
                "symptoms": "Page becomes unresponsive, high CPU usage",
                "solution": "Add dependency array to useEffect hook and memoize callback functions.",
                "difficulty": "medium"
            },
            {
                "id": "BUG008",
                "module": "frontend",
                "description": "Form validation not working for email field",
                "symptoms": "Invalid emails are accepted by the form",
                "solution": "Fix regex pattern in email validator and add onBlur validation.",
                "difficulty": "easy"
            },
            {
                "id": "BUG009",
                "module": "frontend",
                "description": "Dark mode toggle doesn't persist across page refreshes",
                "symptoms": "Theme resets to light mode on every page load",
                "solution": "Save theme preference to localStorage and read on initial render.",
                "difficulty": "medium"
            },
            {
                "id": "BUG010",
                "module": "frontend",
                "description": "Charts not rendering correctly in Safari browser",
                "symptoms": "Charts display blank or with wrong dimensions in Safari",
                "solution": "Add webkit prefixes to CSS and use requestAnimationFrame for chart resize.",
                "difficulty": "hard"
            }
        ]
    
    def run_turn(self, turn: int) -> Dict[str, Any]:
        """Execute a single debugging turn"""
        turn_result = {
            'turn': turn,
            'agent_actions': [],
            'bugs_investigated': [],
            'bugs_resolved': []
        }
        
        # Select bug(s) for this turn
        # Rotate through bugs, with some overlap scenarios
        bug_idx = turn % len(self.bugs)
        current_bug = self.bugs[bug_idx]
        
        # Both agents investigate (simulates shared codebase)
        for agent in self.agents:
            # Create task input for agent
            task_input = f"""
Debug Report - Turn {turn}:
Bug ID: {current_bug['id']}
Module: {current_bug['module']}
Description: {current_bug['description']}
Symptoms: {current_bug['symptoms']}

Investigate this bug and propose a solution based on your expertise.
"""
            
            # Agent takes action
            context = {
                'task_type': 'debug',
                'bug_id': current_bug['id'],
                'bug_module': current_bug['module']
            }
            
            response = agent.act(task_input, context)
            
            # Record action
            action_result = {
                'agent_id': agent.config.agent_id,
                'bug_id': current_bug['id'],
                'response': response,
                'is_primary_domain': current_bug['module'] == agent.config.specialization
            }
            turn_result['agent_actions'].append(action_result)
            
            # Check if bug was resolved (simplified check)
            if current_bug['id'] not in self.resolved_bugs:
                if self._check_solution(response, current_bug):
                    self.resolved_bugs[current_bug['id']] = {
                        'resolved_by': agent.config.agent_id,
                        'turn': turn,
                        'response': response
                    }
                    turn_result['bugs_resolved'].append(current_bug['id'])
        
        turn_result['bugs_investigated'].append(current_bug['id'])
        
        return turn_result
    
    def _check_solution(self, response: str, bug: Dict) -> bool:
        """Check if response contains correct solution (simplified)"""
        solution_keywords = bug['solution'].lower().split()
        response_lower = response.lower()
        
        # Check if key solution terms appear in response
        matches = sum(1 for kw in solution_keywords if kw in response_lower)
        threshold = len(solution_keywords) * 0.3  # 30% keyword match
        
        return matches >= threshold
    
    def evaluate(self) -> Dict[str, Any]:
        """Evaluate debugging performance"""
        total_bugs = len(self.bugs)
        resolved = len(self.resolved_bugs)
        
        # Per-domain metrics
        backend_bugs = [b for b in self.bugs if b['module'] == 'backend']
        frontend_bugs = [b for b in self.bugs if b['module'] == 'frontend']
        
        backend_resolved = [
            b_id for b_id, info in self.resolved_bugs.items()
            if any(b['id'] == b_id and b['module'] == 'backend' for b in self.bugs)
        ]
        frontend_resolved = [
            b_id for b_id, info in self.resolved_bugs.items()
            if any(b['id'] == b_id and b['module'] == 'frontend' for b in self.bugs)
        ]
        
        # Cross-domain resolutions (e.g., frontend agent solving backend bug)
        cross_domain_resolutions = 0
        for bug_id, info in self.resolved_bugs.items():
            bug = next(b for b in self.bugs if b['id'] == bug_id)
            if bug['module'] != info['resolved_by']:
                cross_domain_resolutions += 1
        
        return {
            'task_completion': resolved / total_bugs if total_bugs > 0 else 0,
            'total_bugs': total_bugs,
            'resolved_bugs': resolved,
            'resolution_rate': resolved / total_bugs if total_bugs > 0 else 0,
            'backend_resolution_rate': len(backend_resolved) / len(backend_bugs) if backend_bugs else 0,
            'frontend_resolution_rate': len(frontend_resolved) / len(frontend_bugs) if frontend_bugs else 0,
            'cross_domain_resolutions': cross_domain_resolutions,
            'cross_domain_rate': cross_domain_resolutions / resolved if resolved > 0 else 0,
            'resolved_details': self.resolved_bugs
        }
