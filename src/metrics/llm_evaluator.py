"""
LLM Metric Evaluator

Provides 'deep' metrics using an LLM to evaluate:
1. Domain Purity: Classifies response content domain
2. Retrieval Relevance: Scores relevance of retrieved context
"""

from typing import Dict, Any, List, Optional
import json
import re
from ..utils.llm_client import get_llm_client, GroqClient

class LLMMetricEvaluator:
    def __init__(self, provider: str = "gemini"):
        if provider == "groq":
            self.client = GroqClient(model_name="llama-3.1-8b-instant")
        elif provider == "gemini":
            # Use Gemini 1.5 Pro for high capacity
            self.client = get_llm_client("gemini")
            self.client.model_name = "gemini-1.5-pro-latest"
        else:
            self.client = get_llm_client(provider)
        
    def judge_domain_purity(self, content: str, domains: List[str]) -> str:
        """
        Classifies the content into one of the provided domains.
        
        Args:
            content: The text content to classify
            domains: List of valid domains (e.g., ['technical', 'billing'])
            
        Returns:
            The classified domain or 'mixed'/'unknown'
        """
        domains_str = ", ".join(domains)
        prompt = f"""You are a content classifier. Analyze the following text and classify it into EXACTLY one of these domains: [{domains_str}, mixed, unknown].
        
        Text:
        {content[:1000]}... (truncated)
        
        Reasoning: [Brief explanation]
        Classification: [Domain]
        
        Return ONLY the classification label in the last line.
        """
        
        try:
            response = self.client.generate(prompt, temperature=0.1, max_tokens=100)
            # improved parsing to find the last line or known labels
            last_line = response.strip().split('\n')[-1].lower()
            
            for d in domains:
                if d in last_line:
                    return d
            if 'mixed' in last_line:
                return 'mixed'
            
            return 'unknown'
        except Exception as e:
            print(f"Error evaluating domain purity: {e}")
            return 'unknown'

    def judge_retrieval_relevance(self, query: str, context: str) -> float:
        """
        Scores the relevance of retrieved context for the query.
        
        Args:
            query: The agent's query (or current task)
            context: The retrieved memory content
            
        Returns:
            Score between 0.0 and 1.0
        """
        prompt = f"""You are a relevance judge. Rate how relevant the retrieved context is for addressing the query.
        
        Query: {query}
        
        Retrieved Context:
        {context[:1500]}...
        
        Rate on a scale from 0 to 10.
        0 = Completely irrelevant (noise)
        5 = Partially relevant (some useful info)
        10 = Perfectly relevant (exact information needed)
        
        Output format:
        Score: [0-10]
        """
        
        try:
            response = self.client.generate(prompt, temperature=0.1, max_tokens=50)
            match = re.search(r"Score:\s*(\d+(\.\d+)?)", response, re.IGNORECASE)
            if match:
                score = float(match.group(1))
                return min(1.0, max(0.0, score / 10.0))
            return 0.5 # Default fallback
        except Exception as e:
            print(f"Error evaluating retrieval relevance: {e}")
            return 0.5
