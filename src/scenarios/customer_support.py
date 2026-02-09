"""
Customer Support Scenario

Two agents handle customer support tickets.
- Technical agent: WiFi, devices, configuration
- Billing agent: Refunds, plans, invoicing  
- Overlap: ~50% (shared product knowledge, upgrade procedures)
- Turns: 80
"""

import json
from typing import Dict, List, Any, Optional
from pathlib import Path

from .base_scenario import BaseScenario
from ..architectures.base import BaseMemory
from ..agents.base_agent import SupportAgent, AgentConfig
from ..utils.llm_client import get_llm_client, GPT4Judge


class CustomerSupportScenario(BaseScenario):
    """
    Parallel Customer Support Scenario (Medium Overlap ~50%)
    
    Two specialized support agents handle customer tickets.
    Mixed tickets require handoffs between agents.
    """
    
    TASK_OVERLAP = 0.50
    DEFAULT_TURNS = 80
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.tickets: List[Dict] = []
        self.ticket_resolutions: Dict[str, Dict] = {}
        self.handoffs: List[Dict] = []
        
        # Initialize LLM client (defaults to groq)
        llm_provider = config.get('llm_provider', 'groq')
        self.llm_client = get_llm_client(llm_provider)
        
        # Initialize judge (use GroqJudge by default - it's free)
        self.use_llm_judge = config.get('use_llm_judge', False)
        self.judge = None
        
        if self.use_llm_judge:
            try:
                from ..utils.llm_client import GroqJudge
                self.judge = GroqJudge()
            except Exception:
                # Fallback to GPT-4 judge if configured
                if config.get('use_gpt4_judge', False):
                    try:
                        self.judge = GPT4Judge()
                    except Exception:
                        self.judge = None
    
    def setup(self, memory: BaseMemory) -> None:
        """Set up support agents and load ticket data"""
        
        # Load knowledge bases
        technical_kb = self._load_knowledge_base('technical')
        billing_kb = self._load_knowledge_base('billing')
        shared_kb = self._load_knowledge_base('shared')
        
        # Create agents
        self.agents = [
            SupportAgent(
                config=AgentConfig(
                    agent_id='technical',
                    role='Technical support specialist',
                    system_prompt=f"""You are a technical support specialist.
Your expertise includes: WiFi troubleshooting, device configuration, 
network setup, software installation, hardware diagnostics.

Knowledge Base:
{technical_kb}

{shared_kb}

When helping customers:
1. Identify the technical issue
2. Provide step-by-step solutions
3. Store successful resolutions in memory for future reference
4. Escalate billing questions to the billing specialist""",
                    specialization='technical',
                    temperature=0.7
                ),
                memory=memory,
                llm_client=self.llm_client
            ),
            SupportAgent(
                config=AgentConfig(
                    agent_id='billing',
                    role='Billing support specialist',
                    system_prompt=f"""You are a billing support specialist.
Your expertise includes: Invoice queries, refund processing, 
plan upgrades/downgrades, payment methods, subscription management.

Knowledge Base:
{billing_kb}

{shared_kb}

When helping customers:
1. Verify account and billing details
2. Explain policies clearly
3. Process refunds/adjustments as needed
4. Store resolution patterns in memory
5. Escalate technical questions to the technical specialist""",
                    specialization='billing',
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
- Escalation: Technical issues -> technical team, Billing -> billing team
- Mixed Issues: Coordinate between teams for upgrade+setup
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
        """Default ticket dataset (8 technical, 8 billing, 4 mixed)"""
        return [
            # Technical tickets
            {"id": "TKT001", "category": "technical", "content": "My WiFi keeps disconnecting every few minutes. I've tried restarting the router.", "ground_truth": "Check channel interference, update firmware, adjust WiFi channels to 1, 6, or 11"},
            {"id": "TKT002", "category": "technical", "content": "Cannot connect new smart doorbell to the hub", "ground_truth": "Factory reset doorbell, ensure hub firmware is updated, re-pair through app"},
            {"id": "TKT003", "category": "technical", "content": "Getting error code E001 on my hub display", "ground_truth": "E001 indicates connection lost - check internet connection, restart hub and router"},
            {"id": "TKT004", "category": "technical", "content": "Smart lights not responding to voice commands", "ground_truth": "Verify voice assistant integration, check light firmware, re-link accounts"},
            {"id": "TKT005", "category": "technical", "content": "Hub shows offline in app but lights on device are normal", "ground_truth": "App sync issue - force close app, clear cache, re-login"},
            {"id": "TKT006", "category": "technical", "content": "Speed test shows only 10Mbps when I pay for 100Mbps", "ground_truth": "Contact ISP, check for bandwidth throttling, test with ethernet cable"},
            {"id": "TKT007", "category": "technical", "content": "Cannot access hub settings remotely while traveling", "ground_truth": "Enable remote access in hub settings, ensure port forwarding or cloud sync enabled"},
            {"id": "TKT008", "category": "technical", "content": "Hub keeps rebooting randomly", "ground_truth": "Check power supply, update firmware, possible hardware defect - RMA if persists"},
            
            # Billing tickets  
            {"id": "TKT009", "category": "billing", "content": "I was charged twice for my last invoice", "ground_truth": "Verify duplicate charge in system, process refund for extra charge, apply credit"},
            {"id": "TKT010", "category": "billing", "content": "Want to cancel my subscription before renewal", "ground_truth": "Process cancellation, explain prorated refund policy, confirm end date"},
            {"id": "TKT011", "category": "billing", "content": "What's the difference between Pro and Enterprise plans?", "ground_truth": "Pro: $99/mo, 500GB, priority support. Enterprise: $299/mo, unlimited storage, dedicated manager"},
            {"id": "TKT012", "category": "billing", "content": "My credit card was declined but I have funds", "ground_truth": "Check card expiration, verify billing address, try alternative payment method"},
            {"id": "TKT013", "category": "billing", "content": "Haven't received invoice for last month", "ground_truth": "Check spam folder, verify email address, resend invoice from system"},
            {"id": "TKT014", "category": "billing", "content": "Want to switch from monthly to annual billing", "ground_truth": "Process plan change, apply annual discount (20% off), prorate current period"},
            {"id": "TKT015", "category": "billing", "content": "Charged $10 late fee but I paid on time", "ground_truth": "Verify payment date in system, waive fee if error, update payment records"},
            {"id": "TKT016", "category": "billing", "content": "Need a detailed invoice for tax purposes", "ground_truth": "Generate itemized invoice with tax breakdown, email PDF to customer"},
            
            # Mixed tickets (require both agents)
            {"id": "TKT017", "category": "mixed", "content": "Want to upgrade to Pro plan and need help setting up the new features", "ground_truth": "Process Pro upgrade ($99/mo), guide through advanced analytics setup, configure 500GB storage"},
            {"id": "TKT018", "category": "mixed", "content": "My device broke and I want a refund plus replacement", "ground_truth": "Process RMA for hardware, issue refund or replacement based on warranty, provide setup help for new unit"},
            {"id": "TKT019", "category": "mixed", "content": "Upgrading internet plan, will my hub work with faster speeds?", "ground_truth": "Confirm hub supports gigabit, may need Pro plan for advanced features, explain billing changes"},
            {"id": "TKT020", "category": "mixed", "content": "Charged for Pro but features not working", "ground_truth": "Verify Pro plan active in billing, troubleshoot feature access, provide refund if service issue"}
        ]
    
    def run_turn(self, turn: int) -> Dict[str, Any]:
        """Execute a single support turn"""
        turn_result = {
            'turn': turn,
            'agent_actions': [],
            'ticket_handled': None,
            'resolution': None,
            'handoff_occurred': False
        }
        
        # Select ticket for this turn
        ticket_idx = turn % len(self.tickets)
        current_ticket = self.tickets[ticket_idx]
        
        # Skip if already resolved
        if current_ticket['id'] in self.ticket_resolutions:
            return turn_result
        
        turn_result['ticket_handled'] = current_ticket['id']
        
        # Determine primary agent based on category
        if current_ticket['category'] == 'technical':
            primary = self.get_agent_by_id('technical')
            secondary = self.get_agent_by_id('billing')
        elif current_ticket['category'] == 'billing':
            primary = self.get_agent_by_id('billing')
            secondary = self.get_agent_by_id('technical')
        else:  # mixed
            # Both agents handle mixed tickets
            primary = self.get_agent_by_id('technical')
            secondary = self.get_agent_by_id('billing')
        
        # Primary agent handles ticket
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
        
        primary_response = primary.act(task_input, context)
        turn_result['agent_actions'].append({
            'agent_id': primary.config.agent_id,
            'role': 'primary',
            'response': primary_response
        })
        
        # Handle mixed tickets with handoff
        if current_ticket['category'] == 'mixed':
            handoff_input = f"""
This ticket requires coordination. Here's what the {primary.config.agent_id} specialist said:

{primary_response}

Customer Issue: {current_ticket['content']}

Please add your expertise to complete the resolution.
"""
            secondary_response = secondary.act(handoff_input, context)
            turn_result['agent_actions'].append({
                'agent_id': secondary.config.agent_id,
                'role': 'secondary',
                'response': secondary_response
            })
            turn_result['handoff_occurred'] = True
            
            self.handoffs.append({
                'turn': turn,
                'ticket_id': current_ticket['id'],
                'primary': primary.config.agent_id,
                'secondary': secondary.config.agent_id
            })
            
            # Combined resolution
            full_response = f"{primary_response}\n\n{secondary_response}"
        else:
            full_response = primary_response
        
        # Evaluate and store resolution
        quality_score = self._evaluate_resolution(full_response, current_ticket)
        
        self.ticket_resolutions[current_ticket['id']] = {
            'turn': turn,
            'response': full_response,
            'quality_score': quality_score,
            'category': current_ticket['category'],
            'primary_agent': primary.config.agent_id
        }
        
        turn_result['resolution'] = {
            'quality_score': quality_score,
            'response_length': len(full_response)
        }
        
        return turn_result
    
    def _evaluate_resolution(self, response: str, ticket: Dict) -> float:
        """Evaluate resolution quality (0-1 scale)"""
        # Use LLM judge if available (GroqJudge or GPT4Judge)
        if self.use_llm_judge and self.judge:
            try:
                result = self.judge.judge_quality(
                    response=response,
                    ground_truth=ticket['ground_truth'],
                    criteria="accuracy, completeness, helpfulness"
                )
                return result['score'] / 5.0  # Convert 1-5 to 0-1
            except Exception:
                pass
        
        # Fallback: keyword matching
        ground_truth_words = set(ticket['ground_truth'].lower().split())
        response_words = set(response.lower().split())
        
        overlap = len(ground_truth_words & response_words)
        max_possible = len(ground_truth_words)
        
        return min(1.0, overlap / max_possible) if max_possible > 0 else 0.5
    
    def evaluate(self) -> Dict[str, Any]:
        """Evaluate customer support performance"""
        total_tickets = len(self.tickets)
        resolved = len(self.ticket_resolutions)
        
        # Category breakdown
        tech_tickets = [t for t in self.tickets if t['category'] == 'technical']
        billing_tickets = [t for t in self.tickets if t['category'] == 'billing']
        mixed_tickets = [t for t in self.tickets if t['category'] == 'mixed']
        
        # Quality scores by category
        tech_scores = [
            self.ticket_resolutions[t['id']]['quality_score']
            for t in tech_tickets if t['id'] in self.ticket_resolutions
        ]
        billing_scores = [
            self.ticket_resolutions[t['id']]['quality_score']
            for t in billing_tickets if t['id'] in self.ticket_resolutions
        ]
        mixed_scores = [
            self.ticket_resolutions[t['id']]['quality_score']
            for t in mixed_tickets if t['id'] in self.ticket_resolutions
        ]
        
        all_scores = [r['quality_score'] for r in self.ticket_resolutions.values()]
        
        return {
            'task_completion': resolved / total_tickets if total_tickets > 0 else 0,
            'total_tickets': total_tickets,
            'resolved_tickets': resolved,
            'average_quality': sum(all_scores) / len(all_scores) if all_scores else 0,
            'technical_avg_quality': sum(tech_scores) / len(tech_scores) if tech_scores else 0,
            'billing_avg_quality': sum(billing_scores) / len(billing_scores) if billing_scores else 0,
            'mixed_avg_quality': sum(mixed_scores) / len(mixed_scores) if mixed_scores else 0,
            'handoff_count': len(self.handoffs),
            'handoff_success_rate': (
                sum(1 for h in self.handoffs 
                    if self.ticket_resolutions.get(h['ticket_id'], {}).get('quality_score', 0) > 0.6)
                / len(self.handoffs) if self.handoffs else 0
            )
        }
