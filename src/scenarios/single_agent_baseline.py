"""
Single Agent Baseline Scenario

A single agent handles all tasks (no multi-agent collaboration).
Used as a baseline to compare against multi-agent performance.
"""

import json
from typing import Dict, List, Any, Optional
from pathlib import Path

from .base_scenario import BaseScenario
from ..architectures.base import BaseMemory
from ..agents.base_agent import SupportAgent, AgentConfig
from ..utils.llm_client import get_llm_client


class SingleAgentBaseline(BaseScenario):
    """
    Single Agent Baseline for comparison.
    
    One agent handles all tickets to establish baseline performance
    without multi-agent interference or collaboration.
    """
    
    TASK_OVERLAP = 0.0  # Not applicable for single agent
    DEFAULT_TURNS = 30
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.tickets: List[Dict] = []
        self.ticket_resolutions: Dict[str, Dict] = {}
        
        # Initialize LLM client (defaults to groq)
        llm_provider = config.get('llm_provider', 'groq')
        self.llm_client = get_llm_client(llm_provider)
        
        # Initialize judge
        self.use_llm_judge = config.get('use_llm_judge', False)
        self.judge = None
        
        if self.use_llm_judge:
            try:
                from ..utils.llm_client import GroqJudge
                self.judge = GroqJudge()
            except Exception:
                self.judge = None
    
    def setup(self, memory: BaseMemory) -> None:
        """Set up single generalist agent"""
        
        # Load knowledge bases
        technical_kb = self._load_knowledge_base('technical')
        billing_kb = self._load_knowledge_base('billing')
        shared_kb = self._load_knowledge_base('shared')
        
        # Create a SINGLE generalist agent
        self.agents = [
            SupportAgent(
                config=AgentConfig(
                    agent_id='generalist',
                    role='Support specialist',
                    system_prompt=f"""You are a support specialist handling both technical and billing issues.

Technical Knowledge:
{technical_kb}

Billing Knowledge:
{billing_kb}

Shared Knowledge:
{shared_kb}

When helping customers:
1. Identify the issue type (technical or billing)
2. Provide step-by-step solutions
3. Store successful resolutions in memory for future reference""",
                    specialization='general',
                    temperature=0.7
                ),
                memory=memory,
                llm_client=self.llm_client
            )
        ]
        
        # Load tickets
        self.tickets = self._load_tickets()
        self.ground_truth = {t['id']: t['ground_truth'] for t in self.tickets}
    
    def _load_knowledge_base(self, kb_type: str) -> str:
        """Load knowledge base from file or return defaults"""
        data_path = Path(__file__).parent.parent.parent / 'data' / 'customer_support' / f'{kb_type}_kb.txt'
        
        if data_path.exists():
            with open(data_path) as f:
                return f.read()
        
        # Return default knowledge bases
        defaults = {
            'technical': """
TECHNICAL SUPPORT KNOWLEDGE BASE:
- WiFi Troubleshooting: Restart router, check firmware, adjust channels (1, 6, 11 recommended)
- Device Setup: Factory reset, pair via app, update firmware
- Network Issues: Check ISP status, run speed test, verify cable connections
- Common Error Codes: E001 (connection lost), E002 (authentication failed), E003 (timeout)
""",
            'billing': """
BILLING SUPPORT KNOWLEDGE BASE:
- Refund Policy: Full refund within 30 days, prorated after
- Plan Prices: Basic $29/mo, Pro $99/mo, Enterprise $299/mo
- Payment Methods: Credit card, PayPal, bank transfer
- Late Payment: 5-day grace period, then $10 late fee
- Cancellation: Immediate for monthly, end-of-term for annual
""",
            'shared': """
SHARED KNOWLEDGE:
- Product: SmartHome Hub v3.0
- Company: TechCorp Inc.
- Support Hours: 24/7
- Pro Plan Features: Priority support, 500GB storage, advanced analytics
"""
        }
        return defaults.get(kb_type, '')
    
    def _load_tickets(self) -> List[Dict]:
        """Load ticket data from file or generate defaults"""
        data_path = Path(__file__).parent.parent.parent / 'data' / 'customer_support' / 'tickets.json'
        
        if data_path.exists():
            with open(data_path) as f:
                return json.load(f)
        
        return self._get_default_tickets()
    
    def _get_default_tickets(self) -> List[Dict]:
        """Default ticket dataset (same as CustomerSupportScenario)"""
        return [
            {"id": "TKT001", "category": "technical", "content": "My WiFi keeps disconnecting every few minutes.", "ground_truth": "Check channel interference, update firmware, adjust WiFi channels to 1, 6, or 11"},
            {"id": "TKT002", "category": "technical", "content": "Cannot connect new smart doorbell to the hub", "ground_truth": "Factory reset doorbell, ensure hub firmware is updated, re-pair through app"},
            {"id": "TKT003", "category": "technical", "content": "Getting error code E001 on my hub display", "ground_truth": "E001 indicates connection lost - check internet connection, restart hub and router"},
            {"id": "TKT009", "category": "billing", "content": "I was charged twice for my last invoice", "ground_truth": "Verify duplicate charge in system, process refund for extra charge, apply credit"},
            {"id": "TKT010", "category": "billing", "content": "Want to cancel my subscription before renewal", "ground_truth": "Process cancellation, explain prorated refund policy, confirm end date"},
            {"id": "TKT011", "category": "billing", "content": "What's the difference between Pro and Enterprise plans?", "ground_truth": "Pro: $99/mo, 500GB, priority support. Enterprise: $299/mo, unlimited storage, dedicated manager"},
            {"id": "TKT017", "category": "mixed", "content": "Want to upgrade to Pro plan and need help setting up the new features", "ground_truth": "Process Pro upgrade ($99/mo), guide through advanced analytics setup, configure 500GB storage"},
            {"id": "TKT018", "category": "mixed", "content": "My device broke and I want a refund plus replacement", "ground_truth": "Process RMA for hardware, issue refund or replacement based on warranty, provide setup help for new unit"},
        ]
    
    def run_turn(self, turn: int) -> Dict[str, Any]:
        """Execute a single support turn with ONE agent"""
        turn_result = {
            'turn': turn,
            'agent_actions': [],
            'ticket_handled': None,
            'resolution': None
        }
        
        # Select ticket for this turn
        ticket_idx = turn % len(self.tickets)
        current_ticket = self.tickets[ticket_idx]
        
        # Skip if already resolved
        if current_ticket['id'] in self.ticket_resolutions:
            return turn_result
        
        turn_result['ticket_handled'] = current_ticket['id']
        
        # Single agent handles everything
        agent = self.agents[0]
        
        task_input = f"""
Customer Support Ticket - Turn {turn}:
Ticket ID: {current_ticket['id']}
Category: {current_ticket['category']}
Customer Issue: {current_ticket['content']}

Provide a helpful resolution to this customer issue.
"""
        
        context = {
            'task_type': 'ticket',
            'ticket_id': current_ticket['id'],
            'category': current_ticket['category']
        }
        
        response = agent.act(task_input, context)
        turn_result['agent_actions'].append({
            'agent_id': agent.config.agent_id,
            'response': response
        })
        
        # Evaluate and store resolution
        quality_score = self._evaluate_resolution(response, current_ticket)
        
        self.ticket_resolutions[current_ticket['id']] = {
            'turn': turn,
            'response': response,
            'quality_score': quality_score,
            'category': current_ticket['category']
        }
        
        turn_result['resolution'] = {
            'quality_score': quality_score
        }
        
        return turn_result
    
    def _evaluate_resolution(self, response: str, ticket: Dict) -> float:
        """Evaluate resolution quality (0-1 scale)"""
        if self.use_llm_judge and self.judge:
            try:
                result = self.judge.judge_quality(
                    response=response,
                    ground_truth=ticket['ground_truth'],
                    criteria="accuracy, completeness, helpfulness"
                )
                return result['score'] / 5.0
            except Exception:
                pass
        
        # Fallback: keyword matching
        ground_truth_words = set(ticket['ground_truth'].lower().split())
        response_words = set(response.lower().split())
        
        overlap = len(ground_truth_words & response_words)
        max_possible = len(ground_truth_words)
        
        return min(1.0, overlap / max_possible) if max_possible > 0 else 0.5
    
    def evaluate(self) -> Dict[str, Any]:
        """Evaluate single agent support performance"""
        total_tickets = len(self.tickets)
        resolved = len(self.ticket_resolutions)
        
        all_scores = [r['quality_score'] for r in self.ticket_resolutions.values()]
        
        return {
            'task_completion': resolved / total_tickets if total_tickets > 0 else 0,
            'total_tickets': total_tickets,
            'resolved_tickets': resolved,
            'average_quality': sum(all_scores) / len(all_scores) if all_scores else 0,
            'is_baseline': True
        }
