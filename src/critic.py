"""
Critic Module
Implements self-reflection and answer validation
"""

from typing import Dict, Any
from openai import AzureOpenAI
from src.config import (
    AZURE_API_KEY, AZURE_ENDPOINT,
    AZURE_DEPLOYMENT, AZURE_API_VERSION
)


class Critic:
    """Self-reflection critic for answer validation."""
    
    def __init__(self):
        self.client = AzureOpenAI(
            api_key=AZURE_API_KEY,
            azure_endpoint=AZURE_ENDPOINT,
            api_version=AZURE_API_VERSION
        )
        self.model = AZURE_DEPLOYMENT
        
    def critique_answer(
        self,
        query: str,
        answer: str,
        context: str,
        retrieved_sources: list
    ) -> Dict[str, Any]:
        """
        Critique and validate an answer.
        
        Args:
            query: Original user query
            answer: Generated answer
            context: Retrieved context used
            retrieved_sources: List of source documents
            
        Returns:
            Dictionary with critique results and suggestions
        """
        critique_prompt = f"""You are a critical evaluator. Analyze the following answer for accuracy and groundedness.

**User Query:**
{query}

**Retrieved Context:**
{context}

**Generated Answer:**
{answer}

**Sources Used:**
{', '.join(retrieved_sources) if retrieved_sources else 'None'}

Evaluate the answer based on:
1. **Groundedness**: Is the answer supported by the retrieved context?
2. **Relevance**: Does it directly address the query?
3. **Accuracy**: Are there any inaccuracies or hallucinations?
4. **Completeness**: Is the answer comprehensive?

Provide your evaluation in this format:
- Groundedness Score (0-10):
- Relevance Score (0-10):
- Accuracy Score (0-10):
- Completeness Score (0-10):
- Issues Found:
- Suggestions for Improvement:
- Should Revise (Yes/No):
"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a critical evaluator focused on fact-checking and grounding."},
                    {"role": "user", "content": critique_prompt}
                ],
                temperature=0.3,
                max_tokens=500
            )
            
            critique_text = response.choices[0].message.content
            
            # Parse critique
            should_revise = "yes" in critique_text.lower().split("should revise")[-1][:20]
            
            return {
                "critique": critique_text,
                "should_revise": should_revise,
                "success": True
            }
            
        except Exception as e:
            return {
                "critique": f"Error during critique: {str(e)}",
                "should_revise": False,
                "success": False,
                "error": str(e)
            }
    
    def suggest_revision(
        self,
        query: str,
        original_answer: str,
        critique: str,
        context: str
    ) -> str:
        """
        Suggest revised answer based on critique.
        
        Args:
            query: Original query
            original_answer: Original answer
            critique: Critique feedback
            context: Retrieved context
            
        Returns:
            Suggested revision
        """
        revision_prompt = f"""Based on the critique, revise the answer to be more accurate and grounded.

**Query:**
{query}

**Original Answer:**
{original_answer}

**Critique:**
{critique}

**Available Context:**
{context}

Provide a revised answer that addresses the critique issues while staying strictly grounded in the context."""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a careful answer reviser. Only use information from the provided context."},
                    {"role": "user", "content": revision_prompt}
                ],
                temperature=0.2,
                max_tokens=800
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            return f"Error generating revision: {str(e)}"
