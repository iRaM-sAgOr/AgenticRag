"""
Agentic RAG Module
Main agent implementation using Agno framework with tool calling
"""

from typing import Dict, Any, List
from agno.agent import Agent
from agno.models.openai import OpenAIChat
from openai import OpenAI, AzureOpenAI

from src.vector_store import FAISSVectorStore
from src.retriever import Retriever
from src.critic import Critic
from src.config import (
    AZURE_API_KEY, AZURE_ENDPOINT,
    AZURE_DEPLOYMENT, AZURE_API_VERSION
)


class AgenticRAG:
    """Agentic RAG system with retrieval and self-reflection."""
    
    def __init__(self):
        # Initialize components
        self.vector_store = FAISSVectorStore()
        
        # Load vector store if exists
        if self.vector_store.is_indexed():
            self.vector_store.load()
        else:
            raise ValueError(
                "Vector store not initialized. Please run indexing first:\n"
                "python main.py index"
            )
        
        self.retriever = Retriever(self.vector_store)
        self.critic = Critic()
        
        # Initialize Azure OpenAI model
        if not all([AZURE_API_KEY, AZURE_ENDPOINT, AZURE_DEPLOYMENT]):
            raise ValueError(
                "Azure OpenAI configuration is missing.\n"
                "Please set: AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_DEPLOYMENT"
            )
        
        azure_client = AzureOpenAI(
            api_key=AZURE_API_KEY,
            azure_endpoint=AZURE_ENDPOINT,
            api_version=AZURE_API_VERSION
        )
        self.model = OpenAIChat(
            id=AZURE_DEPLOYMENT,
            client=azure_client
        )
        print(f"🔷 Using Azure OpenAI: {AZURE_ENDPOINT}")
        
        # Initialize agent with retrieval tool
        self.agent = self._create_agent()
        
    def _create_agent(self) -> Agent:
        """Create Agno agent with retrieval tool."""
        
        # Define retrieval tool for the agent
        def retrieve_documents(query: str) -> str:
            """
            Retrieve relevant documents from the knowledge base.
            
            Args:
                query: The search query to find relevant information
                
            Returns:
                Formatted context from retrieved documents
            """
            print(f"🔍 Tool called: retrieve_documents('{query}')")
            results = self.retriever.retrieve(query)
            context = self.retriever.format_context(results)
            return context
        
        # Create agent with tools
        agent = Agent(
            name="RAG Assistant",
            model=self.model,
            tools=[retrieve_documents],
            instructions="""You are a knowledgeable assistant with access to a document knowledge base.

Your goal is to provide accurate, grounded answers based on the retrieved documents.

Guidelines:
1. ALWAYS use the retrieve_documents tool to search for relevant information
2. Base your answer ONLY on the retrieved context
3. If information is not in the retrieved documents, clearly state that
4. Cite specific documents when possible
5. Be concise but comprehensive
6. Never make up information or hallucinate facts
7. If the retrieved context is insufficient, acknowledge the limitation

Always prioritize accuracy over completeness.""",
            markdown=True,
            show_tool_calls=False
        )
        
        return agent
    
    def query(
        self,
        question: str,
        use_reflection: bool = True,
        max_revisions: int = 1
    ) -> Dict[str, Any]:
        """
        Query the agentic RAG system.
        
        Args:
            question: User question
            use_reflection: Whether to use self-reflection
            max_revisions: Maximum number of revisions
            
        Returns:
            Dictionary with answer and metadata
        """
        print(f"\n💭 Query: {question}\n")
        
        # Step 1: Initial retrieval (pre-fetch for critique)
        retrieved_results = self.retriever.retrieve(question)
        context = self.retriever.format_context(retrieved_results)
        sources = self.retriever.get_sources(retrieved_results)
        
        # Step 2: Agent generates answer using tools
        print("🤖 Agent thinking and retrieving...")
        agent_response = self.agent.run(question)
        
        # Extract answer from agent response
        initial_answer = agent_response.content if hasattr(agent_response, 'content') else str(agent_response)
        
        print(f"\n📝 Initial Answer:\n{initial_answer}\n")
        
        # Step 3: Self-reflection (if enabled)
        critique_result = None
        final_answer = initial_answer
        revision_count = 0
        
        if use_reflection and retrieved_results:
            print("🧠 Critic evaluating answer...")
            critique_result = self.critic.critique_answer(
                query=question,
                answer=initial_answer,
                context=context,
                retrieved_sources=sources
            )
            
            print(f"\n📊 Critique:\n{critique_result.get('critique', 'N/A')}\n")
            
            # Step 4: Revision (if needed)
            if critique_result.get("should_revise") and revision_count < max_revisions:
                print("✏️  Revising answer based on critique...")
                revised_answer = self.critic.suggest_revision(
                    query=question,
                    original_answer=initial_answer,
                    critique=critique_result["critique"],
                    context=context
                )
                final_answer = revised_answer
                revision_count += 1
                print(f"\n✅ Revised Answer:\n{final_answer}\n")
        
        return {
            "question": question,
            "answer": final_answer,
            "initial_answer": initial_answer,
            "sources": sources,
            "retrieved_count": len(retrieved_results),
            "critique": critique_result,
            "was_revised": revision_count > 0,
            "revision_count": revision_count
        }
    
    def chat(self, question: str) -> str:
        """
        Simple chat interface.
        
        Args:
            question: User question
            
        Returns:
            Answer string
        """
        result = self.query(question)
        return result["answer"]
