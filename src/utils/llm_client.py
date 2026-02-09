"""
LLM Clients for Multi-Agent Memory Research

Supports multiple providers:
- Gemini (Google)
- Groq (free tier - recommended for cost-free experiments)
- GPT-4 (for judging only)
"""

import os
from typing import List, Dict, Any, Optional
from dataclasses import dataclass


@dataclass
class Message:
    """A message in a conversation"""
    role: str  # 'user' or 'model' or 'assistant'
    content: str


class GroqClient:
    """
    Client for Groq API (free tier).
    
    Free tier limits:
    - 30 requests/minute
    - 14,400 requests/day
    - 6,000 tokens/minute
    - 500,000 tokens/day
    
    Recommended models:
    - llama-3.3-70b-versatile (best quality)
    - llama-3.1-8b-instant (fastest)
    - mixtral-8x7b-32768 (good balance)
    """
    
    def __init__(
        self, 
        model_name: str = "llama-3.3-70b-versatile",
        api_key: Optional[str] = None
    ):
        """
        Initialize Groq client.
        
        Args:
            model_name: Model to use
            api_key: API key (defaults to GROQ_API_KEY env var)
        """
        from groq import Groq
        
        api_key = api_key or os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "No API key provided. Set GROQ_API_KEY environment variable "
                "or pass api_key parameter."
            )
        
        self.client = Groq(api_key=api_key)
        self.model_name = model_name
    
    def generate(
        self, 
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        system_instruction: Optional[str] = None
    ) -> str:
        """
        Generate a single response.
        
        Args:
            prompt: Input prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            system_instruction: Optional system instruction
            
        Returns:
            Generated text
        """
        messages = []
        
        if system_instruction:
            messages.append({
                "role": "system",
                "content": system_instruction
            })
        
        messages.append({
            "role": "user",
            "content": prompt
        })
        
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        return response.choices[0].message.content
    
    def chat(
        self,
        messages: List[Message],
        temperature: float = 0.7,
        max_tokens: int = 1024,
        system_instruction: Optional[str] = None
    ) -> str:
        """
        Multi-turn chat conversation.
        
        Args:
            messages: List of Message objects
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            system_instruction: Optional system instruction
            
        Returns:
            Generated response
        """
        chat_messages = []
        
        if system_instruction:
            chat_messages.append({
                "role": "system",
                "content": system_instruction
            })
        
        for msg in messages:
            role = "assistant" if msg.role == "model" else msg.role
            chat_messages.append({
                "role": role,
                "content": msg.content
            })
        
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=chat_messages,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        return response.choices[0].message.content


class GeminiClient:
    """
    Client for Google Gemini API.
    
    Handles model initialization, chat sessions, and response generation.
    """
    
    def __init__(
        self, 
        model_name: str = "gemini-2.5-flash-lite",
        api_key: Optional[str] = None
    ):
        """
        Initialize Gemini client.
        
        Args:
            model_name: Gemini model to use
            api_key: API key (defaults to GOOGLE_API_KEY env var)
        """
        import google.generativeai as genai
        
        api_key = api_key or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError(
                "No API key provided. Set GOOGLE_API_KEY environment variable "
                "or pass api_key parameter."
            )
        
        genai.configure(api_key=api_key)
        self.genai = genai
        self.model_name = model_name
        self.model = genai.GenerativeModel(model_name)
    
    def generate(
        self, 
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        system_instruction: Optional[str] = None
    ) -> str:
        """Generate a single response."""
        generation_config = self.genai.GenerationConfig(
            temperature=temperature,
            max_output_tokens=max_tokens
        )
        
        if system_instruction:
            model = self.genai.GenerativeModel(
                self.model_name,
                system_instruction=system_instruction
            )
        else:
            model = self.model
        
        response = model.generate_content(
            prompt,
            generation_config=generation_config
        )
        
        return response.text
    
    def chat(
        self,
        messages: List[Message],
        temperature: float = 0.7,
        max_tokens: int = 1024,
        system_instruction: Optional[str] = None
    ) -> str:
        """Multi-turn chat conversation."""
        generation_config = self.genai.GenerationConfig(
            temperature=temperature,
            max_output_tokens=max_tokens
        )
        
        if system_instruction:
            model = self.genai.GenerativeModel(
                self.model_name,
                system_instruction=system_instruction
            )
        else:
            model = self.model
        
        chat = model.start_chat(history=[])
        
        for msg in messages[:-1]:
            if msg.role == 'user':
                chat.send_message(msg.content)
        
        response = chat.send_message(
            messages[-1].content,
            generation_config=generation_config
        )
        
        return response.text


class GroqJudge:
    """
    Use Llama 3 via Groq as a judge for evaluating agent responses.
    
    Free alternative to GPT-4 judge - uses Llama 3 70B for evaluation.
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """Initialize Groq judge"""
        from groq import Groq
        
        api_key = api_key or os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("No Groq API key provided")
        
        self.client = Groq(api_key=api_key)
        self.model_name = "llama-3.1-8b-instant"
    
    def judge_quality(
        self,
        response: str,
        ground_truth: str,
        criteria: str = "accuracy, completeness, clarity"
    ) -> Dict[str, Any]:
        """
        Judge response quality on a 1-5 scale.
        
        Args:
            response: Agent's response
            ground_truth: Expected/correct answer
            criteria: What to judge on
            
        Returns:
            Dictionary with score and reasoning
        """
        prompt = f"""You are an expert evaluator. Judge the following response on a scale of 1-5.

Criteria: {criteria}

Ground Truth (Expected Answer):
{ground_truth}

Response to Judge:
{response}

Provide your judgment in EXACTLY this format:
Score: [1-5]
Reasoning: [Your explanation]

Be strict but fair. A score of 5 means perfect, 4 means very good, 3 means acceptable, 2 means poor, 1 means very poor."""

        try:
            completion = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=300
            )
            
            judgment = completion.choices[0].message.content
            
            # Parse score
            score = 3  # Default
            for line in judgment.split('\n'):
                if 'Score:' in line:
                    try:
                        score_str = line.split(':')[1].strip().split()[0]
                        score = int(score_str.replace('/5', '').strip())
                        score = max(1, min(5, score))  # Clamp to 1-5
                    except:
                        pass
                    break
            
            # Parse reasoning
            reasoning = ""
            if 'Reasoning:' in judgment:
                reasoning_start = judgment.find('Reasoning:')
                reasoning = judgment[reasoning_start:].replace('Reasoning:', '').strip()
            
            return {
                'score': score,
                'reasoning': reasoning,
                'full_judgment': judgment
            }
        except Exception as e:
            # Fallback on error
            return {
                'score': 3,
                'reasoning': f"Evaluation failed: {str(e)}",
                'full_judgment': ""
            }
    
    def check_factual_consistency(
        self,
        statement: str,
        ground_truth_facts: List[str]
    ) -> Dict[str, Any]:
        """
        Check if a statement is factually consistent with ground truth.
        
        Args:
            statement: Statement to check
            ground_truth_facts: List of true facts
            
        Returns:
            Dictionary with consistency score and hallucinations
        """
        facts_str = '\n'.join(f"- {fact}" for fact in ground_truth_facts)
        
        prompt = f"""Check if the following statement is factually consistent with the ground truth.

Ground Truth Facts:
{facts_str}

Statement to Check:
{statement}

Provide:
1. Consistency: [Consistent/Inconsistent/Partially Consistent]
2. Hallucinations: [List any false claims, or "None"]
3. Explanation: [Brief explanation]"""

        try:
            completion = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=300
            )
            
            result = completion.choices[0].message.content
            
            return {
                'result': result,
                'is_hallucinated': 'Inconsistent' in result and 'Consistent' not in result.replace('Inconsistent', '')
            }
        except Exception as e:
            return {
                'result': f"Check failed: {str(e)}",
                'is_hallucinated': False
            }


class GPT4Judge:
    """
    Use GPT-4 as a judge for evaluating agent responses.
    
    Useful for metrics like response quality, resolution accuracy.
    Note: Requires paid OpenAI API. Consider using GroqJudge for free evaluation.
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """Initialize GPT-4 judge"""
        from openai import OpenAI
        
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("No OpenAI API key provided")
        
        self.client = OpenAI(api_key=api_key)
    
    def judge_quality(
        self,
        response: str,
        ground_truth: str,
        criteria: str = "accuracy, completeness, clarity"
    ) -> Dict[str, Any]:
        """
        Judge response quality on a 1-5 scale.
        
        Args:
            response: Agent's response
            ground_truth: Expected/correct answer
            criteria: What to judge on
            
        Returns:
            Dictionary with score and reasoning
        """
        prompt = f"""You are an expert evaluator. Judge the following response on a scale of 1-5.

Criteria: {criteria}

Ground Truth:
{ground_truth}

Response to Judge:
{response}

Provide your judgment in this format:
Score: [1-5]
Reasoning: [Your explanation]

Be strict but fair. A score of 5 means perfect, 4 means very good, 3 means acceptable, 2 means poor, 1 means very poor."""

        completion = self.client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3
        )
        
        judgment = completion.choices[0].message.content
        
        # Parse score
        score_line = [line for line in judgment.split('\n') if 'Score:' in line][0]
        score = int(score_line.split(':')[1].strip().split()[0])
        
        # Parse reasoning
        reasoning_start = judgment.find('Reasoning:')
        reasoning = judgment[reasoning_start:].replace('Reasoning:', '').strip()
        
        return {
            'score': score,
            'reasoning': reasoning,
            'full_judgment': judgment
        }
    
    def check_factual_consistency(
        self,
        statement: str,
        ground_truth_facts: List[str]
    ) -> Dict[str, Any]:
        """
        Check if a statement is factually consistent with ground truth.
        
        Args:
            statement: Statement to check
            ground_truth_facts: List of true facts
            
        Returns:
            Dictionary with consistency score and hallucinations
        """
        facts_str = '\n'.join(f"- {fact}" for fact in ground_truth_facts)
        
        prompt = f"""Check if the following statement is factually consistent with the ground truth.

Ground Truth Facts:
{facts_str}

Statement to Check:
{statement}

Provide:
1. Consistency: [Consistent/Inconsistent/Partially Consistent]
2. Hallucinations: [List any false claims]
3. Explanation: [Brief explanation]"""

        completion = self.client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3
        )
        
        result = completion.choices[0].message.content
        
        return {
            'result': result,
            'is_hallucinated': 'Inconsistent' in result or 'Hallucinations:' in result
        }


class AnthropicClient:
    """
    Client for Anthropic Claude API.
    
    Uses Claude 3.5 Haiku for fast, cost-effective inference.
    """
    
    def __init__(
        self, 
        model_name: str = "claude-3-5-haiku-20241022",
        api_key: Optional[str] = None
    ):
        """
        Initialize Anthropic client.
        
        Args:
            model_name: Model to use (default: claude-3-5-haiku for speed/cost)
            api_key: API key (defaults to ANTHROPIC_API_KEY env var)
        """
        from anthropic import Anthropic
        
        api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError(
                "No API key provided. Set ANTHROPIC_API_KEY environment variable "
                "or pass api_key parameter."
            )
        
        self.client = Anthropic(api_key=api_key)
        self.model_name = model_name
    
    def generate(
        self, 
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        system_instruction: Optional[str] = None
    ) -> str:
        """
        Generate a single response.
        
        Args:
            prompt: Input prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            system_instruction: Optional system instruction
            
        Returns:
            Generated text
        """
        message = self.client.messages.create(
            model=self.model_name,
            max_tokens=max_tokens,
            system=system_instruction or "You are a helpful assistant.",
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=temperature
        )
        
        return message.content[0].text
    
    def chat(
        self,
        messages: List[Message],
        temperature: float = 0.7,
        max_tokens: int = 1024,
        system_instruction: Optional[str] = None
    ) -> str:
        """
        Multi-turn chat conversation.
        
        Args:
            messages: List of Message objects
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            system_instruction: Optional system instruction
            
        Returns:
            Generated response
        """
        chat_messages = []
        
        for msg in messages:
            role = "assistant" if msg.role == "model" else msg.role
            chat_messages.append({
                "role": role,
                "content": msg.content
            })
        
        response = self.client.messages.create(
            model=self.model_name,
            max_tokens=max_tokens,
            system=system_instruction or "You are a helpful assistant.",
            messages=chat_messages,
            temperature=temperature
        )
        
        return response.content[0].text


class OllamaClient:
    """
    Client for Ollama local LLM inference.
    
    Uses OpenAI-compatible API format. No rate limits!
    Recommended models: deepseek-r1:8b, llama3:8b, mistral:7b
    """
    
    def __init__(
        self, 
        model_name: str = "llama3.2:1b",
        base_url: str = "http://localhost:11434/v1"
    ):
        """
        Initialize Ollama client.
        
        Args:
            model_name: Model to use (must be pulled in Ollama first)
            base_url: Ollama server URL (default: localhost:11434)
        """
        from openai import OpenAI
        
        self.client = OpenAI(
            base_url=base_url,
            api_key='ollama'  # Required but ignored by Ollama
        )
        self.model_name = model_name
    
    def generate(
        self, 
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        system_instruction: Optional[str] = None
    ) -> str:
        """
        Generate a single response.
        
        Args:
            prompt: Input prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            system_instruction: Optional system instruction
            
        Returns:
            Generated text
        """
        messages = []
        
        if system_instruction:
            messages.append({
                "role": "system",
                "content": system_instruction
            })
        
        messages.append({
            "role": "user",
            "content": prompt
        })
        
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        return response.choices[0].message.content
    
    def chat(
        self,
        messages: List[Message],
        temperature: float = 0.7,
        max_tokens: int = 1024,
        system_instruction: Optional[str] = None
    ) -> str:
        """
        Multi-turn chat conversation.
        
        Args:
            messages: List of Message objects
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            system_instruction: Optional system instruction
            
        Returns:
            Generated response
        """
        chat_messages = []
        
        if system_instruction:
            chat_messages.append({
                "role": "system",
                "content": system_instruction
            })
        
        for msg in messages:
            role = "assistant" if msg.role == "model" else msg.role
            chat_messages.append({
                "role": role,
                "content": msg.content
            })
        
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=chat_messages,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        return response.choices[0].message.content


class OpenAIClient:
    """
    Client for OpenAI API.
    
    Uses GPT-4o-mini for cost-effective inference.
    """
    
    def __init__(
        self, 
        model_name: str = "gpt-4o-mini",
        api_key: Optional[str] = None
    ):
        """
        Initialize OpenAI client.
        
        Args:
            model_name: Model to use (default: gpt-4o-mini for cost efficiency)
            api_key: API key (defaults to OPENAI_API_KEY env var)
        """
        from openai import OpenAI
        
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "No API key provided. Set OPENAI_API_KEY environment variable "
                "or pass api_key parameter."
            )
        
        self.client = OpenAI(api_key=api_key)
        self.model_name = model_name
    
    def generate(
        self, 
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        system_instruction: Optional[str] = None
    ) -> str:
        """Generate a single response."""
        messages = []
        
        if system_instruction:
            messages.append({
                "role": "system",
                "content": system_instruction
            })
        
        messages.append({
            "role": "user",
            "content": prompt
        })
        
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        return response.choices[0].message.content
    
    def chat(
        self,
        messages: List[Message],
        temperature: float = 0.7,
        max_tokens: int = 1024,
        system_instruction: Optional[str] = None
    ) -> str:
        """Multi-turn chat conversation."""
        chat_messages = []
        
        if system_instruction:
            chat_messages.append({
                "role": "system",
                "content": system_instruction
            })
        
        for msg in messages:
            role = "assistant" if msg.role == "model" else msg.role
            chat_messages.append({
                "role": role,
                "content": msg.content
            })
        
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=chat_messages,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        return response.choices[0].message.content


class OpenRouterClient:
    """
    Client for OpenRouter API.
    
    Uses free models via OpenRouter (e.g. google/gemini-2.0-flash-lite-preview-02-05:free).
    """
    
    def __init__(
        self, 
        model_name: str = "google/gemini-2.0-flash-lite-preview-02-05:free",
        api_key: Optional[str] = None
    ):
        """
        Initialize OpenRouter client.
        
        Args:
            model_name: Model to use (default: google/gemini-2.0-flash-lite-preview-02-05:free)
            api_key: API key (defaults to OPENROUTER_API_KEY env var)
        """
        from openai import OpenAI
        
        api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError(
                "No API key provided. Set OPENROUTER_API_KEY environment variable "
                "or pass api_key parameter."
            )
        
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )
        self.model_name = model_name
    
    def generate(
        self, 
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        system_instruction: Optional[str] = None
    ) -> str:
        """Generate a single response."""
        messages = []
        
        if system_instruction:
            messages.append({
                "role": "system",
                "content": system_instruction
            })
        
        messages.append({
            "role": "user",
            "content": prompt
        })
        
        extra_headers = {
            "HTTP-Referer": "https://github.com/google-deepmind/agentic-coding", # Optional. Site URL for rankings on openrouter.ai.
            "X-Title": "Agentic Coding Research", # Optional. Site title for rankings on openrouter.ai.
        }
        
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            extra_headers=extra_headers
        )
        
        return response.choices[0].message.content
    
    def chat(
        self,
        messages: List[Message],
        temperature: float = 0.7,
        max_tokens: int = 1024,
        system_instruction: Optional[str] = None
    ) -> str:
        """Multi-turn chat conversation."""
        chat_messages = []
        
        if system_instruction:
            chat_messages.append({
                "role": "system",
                "content": system_instruction
            })
        
        for msg in messages:
            role = "assistant" if msg.role == "model" else msg.role
            chat_messages.append({
                "role": role,
                "content": msg.content
            })
            
        extra_headers = {
            "HTTP-Referer": "https://github.com/google-deepmind/agentic-coding", # Optional. Site URL for rankings on openrouter.ai.
            "X-Title": "Agentic Coding Research", # Optional. Site title for rankings on openrouter.ai.
        }
        
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=chat_messages,
            temperature=temperature,
            max_tokens=max_tokens,
            extra_headers=extra_headers
        )
        
        return response.choices[0].message.content


# Convenience function
def get_llm_client(provider: str = "groq") -> Any:
    """
    Get LLM client based on provider name.
    
    Args:
        provider: "groq", "gemini", "anthropic", "ollama", "openai", "openrouter", or "gpt4"
        
    Returns:
        LLM client instance
    """
    if provider == "groq":
        return GroqClient()
    elif provider == "gemini":
        return GeminiClient()
    elif provider == "anthropic":
        return AnthropicClient()
    elif provider == "ollama":
        return OllamaClient()
    elif provider == "openai":
        return OpenAIClient()
    elif provider == "openrouter":
        return OpenRouterClient()
    elif provider == "gpt4":
        from openai import OpenAI
        return OpenAI()
    else:
        raise ValueError(f"Unknown provider: {provider}. Use 'groq', 'gemini', 'anthropic', 'ollama', 'openai', 'openrouter', or 'gpt4'")