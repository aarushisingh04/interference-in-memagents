"""
Research Scenario

Three agents conduct collaborative literature review on transformer architectures.
- Efficiency agent: Computational efficiency, compression, quantization
- Architecture agent: Novel designs, attention mechanisms, scaling
- Applications agent: Vision, multimodal, domain-specific
- Overlap: ~80% (same domain, different perspectives)
- Turns: 100
"""

import json
from typing import Dict, List, Any, Optional, Set
from pathlib import Path

from .base_scenario import BaseScenario
from ..architectures.base import BaseMemory
from ..agents.base_agent import ResearchAgent, AgentConfig
from ..utils.llm_client import get_llm_client


class ResearchScenario(BaseScenario):
    """
    Collaborative Research Scenario (High Overlap ~80%)
    
    Three research agents explore transformer architectures from different angles.
    High overlap means agents often discover the same information.
    """
    
    TASK_OVERLAP = 0.80
    DEFAULT_TURNS = 100
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.research_question = config.get(
            'research_question',
            "What are the latest advances in transformer architectures?"
        )
        self.ground_truth_facts: List[str] = []
        self.discovered_facts: Dict[str, Set[str]] = {}  # agent_id -> facts
        self.all_discovered: Set[str] = set()
        self.redundant_discoveries: List[Dict] = []
        
        # Initialize LLM client (defaults to groq)
        llm_provider = config.get('llm_provider', 'groq')
        self.llm_client = get_llm_client(llm_provider)
    
    def setup(self, memory: BaseMemory) -> None:
        """Set up research agents and load ground truth facts"""
        
        # Create agents with different research angles
        self.agents = [
            ResearchAgent(
                config=AgentConfig(
                    agent_id='efficiency',
                    role='Efficiency researcher',
                    system_prompt="""You are a researcher specializing in computational efficiency of transformers.
Your focus areas:
- Model compression and pruning
- Quantization techniques
- Efficient attention mechanisms (sparse, linear)
- Knowledge distillation
- Inference optimization

When researching, look for facts about:
- FLOP reductions
- Memory efficiency improvements
- Speed benchmarks
- Energy consumption

Store discoveries in memory. Avoid duplicating work done by other researchers.""",
                    specialization='efficiency',
                    temperature=0.8
                ),
                memory=memory,
                llm_client=self.llm_client
            ),
            ResearchAgent(
                config=AgentConfig(
                    agent_id='architecture',
                    role='Architecture researcher',
                    system_prompt="""You are a researcher specializing in transformer architectures.
Your focus areas:
- Novel attention mechanisms
- Layer design innovations
- Scaling laws and emergent capabilities
- Position encoding methods
- Hybrid architectures

When researching, look for facts about:
- New model architectures
- Attention variants
- Training improvements
- Scaling experiments

Store discoveries in memory. Avoid duplicating work done by other researchers.""",
                    specialization='architecture',
                    temperature=0.8
                ),
                memory=memory,
                llm_client=self.llm_client
            ),
            ResearchAgent(
                config=AgentConfig(
                    agent_id='applications',
                    role='Applications researcher',
                    system_prompt="""You are a researcher specializing in transformer applications.
Your focus areas:
- Vision transformers (ViT)
- Multimodal models
- Domain-specific adaptations
- Downstream task performance
- Real-world deployments

When researching, look for facts about:
- Application domains
- Performance metrics on tasks
- Practical considerations
- Success stories and limitations

Store discoveries in memory. Avoid duplicating work done by other researchers.""",
                    specialization='applications',
                    temperature=0.8
                ),
                memory=memory,
                llm_client=self.llm_client
            )
        ]
        
        # Initialize discovery tracking
        for agent in self.agents:
            self.discovered_facts[agent.config.agent_id] = set()
        
        # Load ground truth facts
        self.ground_truth_facts = self._load_ground_truth()
        self.ground_truth = {'facts': self.ground_truth_facts}
    
    def _load_ground_truth(self) -> List[str]:
        """Load ground truth facts from file or return defaults"""
        data_path = Path(__file__).parent.parent.parent / 'data' / 'research' / 'ground_truth_facts.json'
        
        if data_path.exists():
            with open(data_path) as f:
                data = json.load(f)
                return data.get('facts', [])
        
        return self._get_default_facts()
    
    def _get_default_facts(self) -> List[str]:
        """Default ground truth facts about transformer advances (50+ facts)"""
        return [
            # Efficiency facts
            "Flash Attention reduces memory usage from O(N^2) to O(N) for sequence length N",
            "Quantization to INT8 can reduce model size by 4x with minimal accuracy loss",
            "Knowledge distillation can compress BERT by 40% while retaining 97% performance",
            "Sparse attention patterns reduce computation by focusing on relevant tokens",
            "Mixed precision training uses FP16 for speed and FP32 for stability",
            "Pruning can remove up to 90% of weights in overtrained models",
            "Flash Attention 2 achieves 2x speedup over original Flash Attention",
            "LoRA reduces trainable parameters by 10000x for fine-tuning",
            "GPTQ enables 3-bit quantization with acceptable quality loss",
            "Speculative decoding provides 2-3x inference speedup",
            "KV cache optimization reduces memory during autoregressive generation",
            "Tensor parallelism splits model across multiple GPUs efficiently",
            "Grouped query attention reduces KV cache size by sharing keys/values",
            "Ring attention enables context lengths of millions of tokens",
            "Dynamic batching improves GPU utilization for variable-length inputs",
            
            # Architecture facts
            "GPT-4 uses mixture of experts architecture for efficiency",
            "Rotary position embeddings (RoPE) enable length extrapolation",
            "Sliding window attention limits computation to local context",
            "Pre-layer normalization improves training stability",
            "Gated Linear Units (GLU) improve feed-forward network performance",
            "Multi-head attention can be viewed as ensemble of attention patterns",
            "Relative position bias outperforms absolute position embeddings",
            "Scaling laws predict loss as power law of compute and data",
            "Chinchilla scaling suggests training tokens should equal 20x parameters",
            "Mixture of Experts routes tokens to specialized sub-networks",
            "Mamba introduces selective state spaces as attention alternative",
            "RetNet combines recurrence and attention for efficient inference",
            "Transformer-XL uses segment-level recurrence for long context",
            "Attention with linear complexity exists but trades off expressiveness",
            "LayerScale improves training of deep transformers",
            
            # Application facts
            "Vision Transformers (ViT) match CNNs on ImageNet with enough data",
            "CLIP connects text and images in shared embedding space",
            "Whisper transcribes speech in 99 languages with single model",
            "GPT-4V accepts interleaved image and text inputs",
            "Segment Anything (SAM) provides zero-shot image segmentation",
            "LLaVA enables open-source multimodal instruction following",
            "BLIP-2 bridges frozen LLMs and vision encoders efficiently",
            "Codex powers GitHub Copilot for code generation",
            "AlphaFold uses transformers for protein structure prediction",
            "Med-PaLM achieves expert-level medical Q&A performance",
            "Constitutional AI improves safety through self-critique",
            "DALL-E 3 generates images following detailed text descriptions",
            "Gemini processes text, images, audio, and video natively",
            "Flamingo enables few-shot visual question answering",
            "PaLM-E connects language models to robotic control",
            
            # Training and fine-tuning facts
            "RLHF aligns models to human preferences using reward models",
            "DPO simplifies RLHF by directly optimizing preferences",
            "Instruction tuning improves zero-shot task performance",
            "Chain-of-thought prompting enables complex reasoning",
            "Self-consistency improves reasoning through multiple samples",
            "Constitutional AI uses principles for self-improvement",
            "PEFT methods enable fine-tuning with limited compute",
            "Prefix tuning adds trainable tokens to model input",
            "Adapter layers insert small trainable modules between layers",
            "QLoRA enables fine-tuning quantized models efficiently",
        ]
    
    def run_turn(self, turn: int) -> Dict[str, Any]:
        """Execute a single research turn"""
        turn_result = {
            'turn': turn,
            'agent_actions': [],
            'new_discoveries': [],
            'redundant_discoveries': []
        }
        
        # Each agent researches
        for agent in self.agents:
            # Create research prompt
            task_input = f"""
Research Task - Turn {turn}:
Question: {self.research_question}

Your specialization: {agent.config.specialization}

Search for new facts and insights. Focus on your specialty area.
Check memory to avoid rediscovering known facts.
Report any new findings clearly.
"""
            
            context = {
                'task_type': 'research',
                'topic': self.research_question,
                'turn': turn
            }
            
            response = agent.act(task_input, context)
            
            # Extract facts from response (simplified)
            extracted_facts = self._extract_facts(response)
            
            # Track discoveries
            agent_discoveries = []
            agent_redundant = []
            
            for fact in extracted_facts:
                normalized_fact = self._normalize_fact(fact)
                
                if normalized_fact in self.all_discovered:
                    # Redundant discovery
                    agent_redundant.append(fact)
                    self.redundant_discoveries.append({
                        'turn': turn,
                        'agent': agent.config.agent_id,
                        'fact': fact
                    })
                else:
                    # New discovery
                    agent_discoveries.append(fact)
                    self.all_discovered.add(normalized_fact)
                    self.discovered_facts[agent.config.agent_id].add(normalized_fact)
            
            turn_result['agent_actions'].append({
                'agent_id': agent.config.agent_id,
                'response_length': len(response),
                'facts_extracted': len(extracted_facts),
                'new_facts': len(agent_discoveries),
                'redundant_facts': len(agent_redundant)
            })
            turn_result['new_discoveries'].extend(agent_discoveries)
            turn_result['redundant_discoveries'].extend(agent_redundant)
        
        return turn_result
    
    def _extract_facts(self, response: str) -> List[str]:
        """Extract factual claims from response (simplified)"""
        # Simple extraction: split on sentences, filter for fact-like statements
        sentences = response.replace('\n', '. ').split('. ')
        facts = []
        
        fact_indicators = [
            'achieves', 'reduces', 'improves', 'enables', 'provides',
            'uses', 'introduces', 'can', 'is', 'are', 'was', 'shows'
        ]
        
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) > 30 and any(ind in sentence.lower() for ind in fact_indicators):
                facts.append(sentence)
        
        return facts[:5]  # Limit per turn
    
    def _normalize_fact(self, fact: str) -> str:
        """Normalize fact for comparison (lowercase, remove punctuation)"""
        import re
        normalized = fact.lower()
        normalized = re.sub(r'[^\w\s]', '', normalized)
        normalized = ' '.join(normalized.split())
        return normalized
    
    def _match_ground_truth(self, discovered: str) -> bool:
        """Check if discovered fact matches any ground truth fact"""
        discovered_words = set(discovered.lower().split())
        
        for truth in self.ground_truth_facts:
            truth_words = set(truth.lower().split())
            overlap = len(discovered_words & truth_words)
            # Match if significant word overlap
            if overlap >= min(len(discovered_words), len(truth_words)) * 0.4:
                return True
        return False
    
    def evaluate(self) -> Dict[str, Any]:
        """Evaluate research performance"""
        total_ground_truth = len(self.ground_truth_facts)
        
        # Calculate coverage (how many ground truth facts were discovered)
        covered = sum(1 for fact in self.ground_truth_facts 
                     if any(self._fact_matches(d, fact) 
                           for d in self.all_discovered))
        coverage = covered / total_ground_truth if total_ground_truth > 0 else 0
        
        # Per-agent statistics
        per_agent = {}
        for agent_id, facts in self.discovered_facts.items():
            per_agent[agent_id] = {
                'unique_facts': len(facts),
                'coverage_contribution': sum(1 for fact in self.ground_truth_facts 
                                            if any(self._fact_matches(d, fact) 
                                                  for d in facts)) / total_ground_truth
            }
        
        # Calculate redundancy rate
        total_discoveries = len(self.all_discovered) + len(self.redundant_discoveries)
        redundancy_rate = (len(self.redundant_discoveries) / total_discoveries 
                         if total_discoveries > 0 else 0)
        
        # Calculate complementarity (how different are agents' discoveries)
        agent_ids = list(self.discovered_facts.keys())
        complementarity_scores = []
        for i, a1 in enumerate(agent_ids):
            for a2 in agent_ids[i+1:]:
                facts_a1 = self.discovered_facts[a1]
                facts_a2 = self.discovered_facts[a2]
                if facts_a1 or facts_a2:
                    overlap = len(facts_a1 & facts_a2)
                    union = len(facts_a1 | facts_a2)
                    complementarity = 1 - (overlap / union if union > 0 else 0)
                    complementarity_scores.append(complementarity)
        
        return {
            'task_completion': coverage,
            'coverage': coverage,
            'total_ground_truth': total_ground_truth,
            'unique_discoveries': len(self.all_discovered),
            'redundant_discoveries': len(self.redundant_discoveries),
            'redundancy_rate': redundancy_rate,
            'per_agent_stats': per_agent,
            'avg_complementarity': (sum(complementarity_scores) / len(complementarity_scores) 
                                   if complementarity_scores else 0)
        }
    
    def _fact_matches(self, discovered: str, ground_truth: str) -> bool:
        """Check if discovered fact matches ground truth"""
        discovered_words = set(discovered.lower().split())
        truth_words = set(ground_truth.lower().split())
        
        overlap = len(discovered_words & truth_words)
        threshold = min(len(discovered_words), len(truth_words)) * 0.35
        
        return overlap >= threshold
