"""
Main Entry Point
Handles indexing, chat, and API commands
"""

import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.document_processor import DocumentProcessor
from src.vector_store import FAISSVectorStore
from cli.chat import start_chat
from api.server import start_server


def index_documents():
    """Index documents from the documents/ folder."""
    print("\n" + "=" * 70)
    print("📇 INDEXING DOCUMENTS")
    print("=" * 70 + "\n")
    
    try:
        # Initialize processor and vector store
        processor = DocumentProcessor()
        vector_store = FAISSVectorStore()
        
        # Process documents
        chunks, embeddings = processor.process_documents()
        
        # Create and save index
        vector_store.create_index(embeddings, chunks)
        vector_store.save()
        
        print("\n" + "=" * 70)
        print("✅ INDEXING COMPLETE")
        print("=" * 70)
        print(f"\n📊 Summary:")
        print(f"  • Total chunks: {len(chunks)}")
        print(f"  • Vector dimension: {embeddings.shape[1]}")
        print(f"  • Storage location: vector_store/")
        print(f"\n💡 Next steps:")
        print(f"  • Start chat: python main.py chat")
        print(f"  • Start API: python main.py serve")
        print()
        
    except Exception as e:
        print(f"\n❌ Error during indexing: {e}")
        sys.exit(1)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Agentic RAG - Domain Knowledge QA System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py index              # Index documents
  python main.py chat               # Start CLI chat
  python main.py serve              # Start API server
  python main.py serve --port 8080  # Start API on custom port
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Index command
    subparsers.add_parser("index", help="Index documents from documents/ folder")
    
    # Chat command
    subparsers.add_parser("chat", help="Start interactive CLI chat")
    
    # Serve command
    serve_parser = subparsers.add_parser("serve", help="Start FastAPI server")
    serve_parser.add_argument("--host", default="0.0.0.0", help="Host address (default: 0.0.0.0)")
    serve_parser.add_argument("--port", type=int, default=8000, help="Port number (default: 8000)")
    
    args = parser.parse_args()
    
    # Print banner
    print("\n" + "=" * 70)
    print("🤖  AGENTIC RAG SYSTEM")
    print("    Domain Knowledge QA with Self-Reflection")
    print("=" * 70 + "\n")
    
    # Execute command
    if args.command == "index":
        index_documents()
    
    elif args.command == "chat":
        start_chat()
    
    elif args.command == "serve":
        start_server(host=args.host, port=args.port)
    
    else:
        parser.print_help()
        print("\n💡 Tip: Start by indexing your documents:")
        print("   python main.py index\n")


if __name__ == "__main__":
    main()
