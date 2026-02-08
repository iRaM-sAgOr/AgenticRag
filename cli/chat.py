"""
CLI Chat Interface
Interactive command-line chat with the RAG system
"""

import sys
from typing import Optional
from src.agent import AgenticRAG


class ChatCLI:
    """Command-line chat interface."""
    
    def __init__(self):
        self.agent: Optional[AgenticRAG] = None
        self.use_reflection = True
        
    def initialize(self):
        """Initialize the RAG agent."""
        print("🚀 Initializing Agentic RAG system...")
        try:
            self.agent = AgenticRAG()
            print("✅ System ready!\n")
            return True
        except Exception as e:
            print(f"❌ Failed to initialize: {e}")
            print("\nPlease run 'python main.py index' first to index documents.")
            return False
    
    def print_banner(self):
        """Print welcome banner."""
        print("=" * 70)
        print("🤖  AGENTIC RAG - Domain Knowledge QA System")
        print("=" * 70)
        print("\nCommands:")
        print("  - Type your question and press Enter")
        print("  - '/toggle' - Toggle self-reflection on/off")
        print("  - '/sources' - Show sources for last query")
        print("  - '/help' - Show help")
        print("  - '/quit' or 'exit' - Exit the chat")
        print("\n" + "=" * 70 + "\n")
    
    def print_help(self):
        """Print help message."""
        print("\n📖 Help:")
        print("  • Ask any question about your documents")
        print("  • The system uses retrieval to find relevant information")
        print("  • Self-reflection validates answers for accuracy")
        print("  • Sources are shown with each answer")
        print(f"  • Self-reflection is currently {'ON' if self.use_reflection else 'OFF'}")
        print()
    
    def run(self):
        """Run the interactive chat loop."""
        if not self.initialize():
            return
        
        self.print_banner()
        
        last_result = None
        
        while True:
            try:
                # Get user input
                user_input = input("You: ").strip()
                
                if not user_input:
                    continue
                
                # Handle commands
                if user_input.lower() in ['/quit', 'exit', 'quit']:
                    print("\n👋 Goodbye!")
                    break
                
                elif user_input.lower() == '/help':
                    self.print_help()
                    continue
                
                elif user_input.lower() == '/toggle':
                    self.use_reflection = not self.use_reflection
                    status = "ON" if self.use_reflection else "OFF"
                    print(f"\n🔄 Self-reflection toggled {status}\n")
                    continue
                
                elif user_input.lower() == '/sources':
                    if last_result and last_result.get("sources"):
                        print(f"\n📚 Sources from last query:")
                        for i, source in enumerate(last_result["sources"], 1):
                            print(f"  {i}. {source}")
                        print()
                    else:
                        print("\n⚠️  No sources available\n")
                    continue
                
                # Process query
                print()
                result = self.agent.query(
                    question=user_input,
                    use_reflection=self.use_reflection
                )
                
                # Display answer
                print("\n" + "─" * 70)
                print(f"🤖 Assistant:\n")
                print(result["answer"])
                print("\n" + "─" * 70)
                
                # Display sources
                if result["sources"]:
                    print(f"📚 Sources: {', '.join(result['sources'])}")
                
                # Display reflection info
                if result["was_revised"]:
                    print("✨ Answer was refined through self-reflection")
                
                print(f"📊 Retrieved {result['retrieved_count']} relevant chunks")
                print()
                
                last_result = result
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}\n")


def start_chat():
    """Start the CLI chat interface."""
    cli = ChatCLI()
    cli.run()


if __name__ == "__main__":
    start_chat()
