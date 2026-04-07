#!/usr/bin/env python3
"""
Example usage of the Enhanced RAG system with different LLM backends
"""

from rag_system_enhanced import EnhancedRAG
import os

def test_simple_backend():
    """Test with simple backend (no LLM)"""
    print("🧪 Testing Simple Backend")
    print("-" * 30)
    
    rag = EnhancedRAG(llm_backend="simple")
    
    # Load embeddings if they exist
    if os.path.exists("data/tax_embeddings.pkl"):
        rag.load_embeddings("data/tax_embeddings.pkl")
    else:
        print("No embeddings found. Please run the main script first.")
        return
    
    # Test questions
    questions = [
        "What is the income tax rate for individuals?",
        "What are the deductions allowed under section 80C?",
        "What is the penalty for late filing of returns?"
    ]
    
    for question in questions:
        print(f"\n❓ Question: {question}")
        answer = rag.answer_question(question)
        print(f"💡 Answer: {answer[:200]}...")
        print("-" * 50)

def test_huggingface_backend():
    """Test with Hugging Face backend"""
    print("🧪 Testing Hugging Face Backend")
    print("-" * 30)
    
    try:
        rag = EnhancedRAG(llm_backend="huggingface")
        
        if os.path.exists("data/tax_embeddings.pkl"):
            rag.load_embeddings("data/tax_embeddings.pkl")
        else:
            print("No embeddings found. Please run the main script first.")
            return
        
        question = "What is the basic exemption limit for income tax?"
        print(f"\n❓ Question: {question}")
        answer = rag.answer_question(question)
        print(f"💡 Answer: {answer}")
        
    except Exception as e:
        print(f"❌ Error with Hugging Face backend: {e}")
        print("Make sure you have installed: pip install transformers torch")

def test_ollama_backend():
    """Test with Ollama backend"""
    print("🧪 Testing Ollama Backend")
    print("-" * 30)
    
    try:
        rag = EnhancedRAG(llm_backend="ollama")
        
        if os.path.exists("data/tax_embeddings.pkl"):
            rag.load_embeddings("data/tax_embeddings.pkl")
        else:
            print("No embeddings found. Please run the main script first.")
            return
        
        question = "What are the different types of income under the Income Tax Act?"
        print(f"\n❓ Question: {question}")
        answer = rag.answer_question(question)
        print(f"💡 Answer: {answer}")
        
    except Exception as e:
        print(f"❌ Error with Ollama backend: {e}")
        print("Make sure you have:")
        print("1. Installed: pip install ollama")
        print("2. Downloaded Ollama from https://ollama.ai/")
        print("3. Pulled a model: ollama pull llama2")

def main():
    print("🚀 RAG System Example Usage")
    print("=" * 50)
    
    # Check if embeddings exist
    if not os.path.exists("data/tax_embeddings.pkl"):
        print("❌ No embeddings found!")
        print("Please run 'python rag_system_enhanced.py' first to create embeddings.")
        return
    
    print("Choose a test:")
    print("1. Simple backend test")
    print("2. Hugging Face backend test")
    print("3. Ollama backend test")
    print("4. Run all tests")
    
    choice = input("\nEnter your choice (1-4): ").strip()
    
    if choice == "1":
        test_simple_backend()
    elif choice == "2":
        test_huggingface_backend()
    elif choice == "3":
        test_ollama_backend()
    elif choice == "4":
        test_simple_backend()
        test_huggingface_backend()
        test_ollama_backend()
    else:
        print("Invalid choice.")

if __name__ == "__main__":
    main()

