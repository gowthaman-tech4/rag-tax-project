import os
import json
import pickle
from typing import List, Dict, Any
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import re

# Optional imports for different LLM backends
try:
    from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

class EnhancedRAG:
    def __init__(self, model_name="all-MiniLM-L6-v2", llm_backend="simple"):
        """Initialize the enhanced RAG system with LLM support"""
        self.model = SentenceTransformer(model_name)
        self.documents = []
        self.embeddings = None
        self.chunk_size = 500
        self.chunk_overlap = 50
        self.llm_backend = llm_backend
        self.llm_pipeline = None
        
        # Initialize LLM based on backend
        self._initialize_llm()
        
    def _initialize_llm(self):
        """Initialize the LLM based on the selected backend"""
        if self.llm_backend == "huggingface":
            self._init_huggingface_llm()
        elif self.llm_backend == "ollama":
            self._init_ollama_llm()
        else:
            print("Using simple text generation (no LLM)")
    
    def _init_huggingface_llm(self):
        """Initialize Hugging Face transformers LLM"""
        if not TRANSFORMERS_AVAILABLE:
            print("Transformers not available. Install with: pip install transformers torch")
            self.llm_backend = "simple"
            return
        
        try:
            # Using a small, efficient model for local inference
            model_name = "microsoft/DialoGPT-small"  # You can change this to other models
            print(f"Loading Hugging Face model: {model_name}")
            self.llm_pipeline = pipeline(
                "text-generation",
                model=model_name,
                tokenizer=model_name,
                max_length=512,
                do_sample=True,
                temperature=0.7,
                pad_token_id=50256
            )
            print("Hugging Face LLM initialized successfully")
        except Exception as e:
            print(f"Error initializing Hugging Face LLM: {e}")
            self.llm_backend = "simple"
    
    def _init_ollama_llm(self):
        """Initialize Ollama LLM"""
        if not OLLAMA_AVAILABLE:
            print("Ollama not available. Install with: pip install ollama")
            self.llm_backend = "simple"
            return
        
        try:
            # Check if Ollama is running and has models
            models = ollama.list()
            if not models['models']:
                print("No Ollama models found. Please install a model first:")
                print("ollama pull llama2")
                self.llm_backend = "simple"
                return
            
            self.llm_model = "llama2"  # Default model, you can change this
            print(f"Ollama LLM initialized with model: {self.llm_model}")
        except Exception as e:
            print(f"Error initializing Ollama LLM: {e}")
            self.llm_backend = "simple"
    
    def load_document(self, file_path: str):
        """Load and chunk the document"""
        print(f"Loading document from {file_path}...")
        with open(file_path, 'r', encoding='utf-8') as file:
            text = file.read()
        
        chunks = self._chunk_text(text)
        self.documents = chunks
        print(f"Document loaded and chunked into {len(chunks)} pieces")
        
    def _chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks"""
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            if end < len(text):
                sentence_end = text.rfind('.', start, end)
                if sentence_end > start + self.chunk_size // 2:
                    end = sentence_end + 1
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            start = end - self.chunk_overlap
            if start >= len(text):
                break
                
        return chunks
    
    def create_embeddings(self):
        """Create embeddings for all document chunks"""
        print("Creating embeddings...")
        self.embeddings = self.model.encode(self.documents)
        print(f"Created embeddings with shape: {self.embeddings.shape}")
    
    def save_embeddings(self, file_path: str):
        """Save embeddings and documents to file"""
        data = {
            'documents': self.documents,
            'embeddings': self.embeddings.tolist()
        }
        with open(file_path, 'wb') as file:
            pickle.dump(data, file)
        print(f"Embeddings saved to {file_path}")
    
    def load_embeddings(self, file_path: str):
        """Load embeddings and documents from file"""
        with open(file_path, 'rb') as file:
            data = pickle.load(file)
        self.documents = data['documents']
        self.embeddings = np.array(data['embeddings'])
        print(f"Embeddings loaded from {file_path}")
    
    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Search for relevant documents using semantic similarity"""
        if self.embeddings is None:
            raise ValueError("No embeddings found. Please create embeddings first.")
        
        query_embedding = self.model.encode([query])
        similarities = cosine_similarity(query_embedding, self.embeddings)[0]
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            results.append({
                'document': self.documents[idx],
                'similarity': float(similarities[idx]),
                'index': int(idx)
            })
        
        return results
    
    def answer_question(self, question: str, context_chunks: int = 3) -> str:
        """Answer a question using retrieved context and LLM"""
        results = self.search(question, top_k=context_chunks)
        
        if not results:
            return "I couldn't find relevant information to answer your question."
        
        context = "\n\n".join([result['document'] for result in results])
        
        # Generate answer using the selected LLM backend
        if self.llm_backend == "huggingface":
            return self._generate_huggingface_answer(question, context)
        elif self.llm_backend == "ollama":
            return self._generate_ollama_answer(question, context)
        else:
            return self._generate_simple_answer(question, context)
    
    def _generate_huggingface_answer(self, question: str, context: str) -> str:
        """Generate answer using Hugging Face transformers"""
        try:
            prompt = f"""Based on the following context from the Income Tax Act 1961, answer the question.

Context: {context[:1000]}

Question: {question}

Answer:"""
            
            response = self.llm_pipeline(
                prompt,
                max_length=len(prompt.split()) + 100,
                num_return_sequences=1,
                temperature=0.7,
                do_sample=True
            )
            
            answer = response[0]['generated_text']
            # Extract only the answer part
            if "Answer:" in answer:
                answer = answer.split("Answer:")[-1].strip()
            
            return f"Based on the Income Tax Act 1961:\n\n{answer}"
            
        except Exception as e:
            print(f"Error with Hugging Face LLM: {e}")
            return self._generate_simple_answer(question, context)
    
    def _generate_ollama_answer(self, question: str, context: str) -> str:
        """Generate answer using Ollama"""
        try:
            prompt = f"""Based on the following context from the Income Tax Act 1961, answer the question.

Context: {context[:1000]}

Question: {question}

Answer:"""
            
            response = ollama.generate(
                model=self.llm_model,
                prompt=prompt,
                options={
                    'temperature': 0.7,
                    'top_p': 0.9,
                    'max_tokens': 200
                }
            )
            
            answer = response['response']
            return f"Based on the Income Tax Act 1961:\n\n{answer}"
            
        except Exception as e:
            print(f"Error with Ollama LLM: {e}")
            return self._generate_simple_answer(question, context)
    
    def _generate_simple_answer(self, question: str, context: str) -> str:
        """Generate a simple answer based on context (fallback)"""
        lines = context.split('\n')
        relevant_lines = []
        
        question_words = question.lower().split()
        
        for line in lines:
            line_lower = line.lower()
            if any(word in line_lower for word in question_words if len(word) > 3):
                relevant_lines.append(line.strip())
        
        if relevant_lines:
            answer = '\n'.join(relevant_lines[:5])
            return f"Based on the Income Tax Act 1961:\n\n{answer}"
        else:
            return f"Here's the relevant information from the Income Tax Act 1961:\n\n{context[:1000]}..."

def main():
    print("Enhanced RAG Tax Assistant")
    print("=" * 50)
    print("Available LLM backends:")
    print("1. simple - Basic text matching (no LLM)")
    print("2. huggingface - Local Hugging Face models")
    print("3. ollama - Ollama local models")
    
    backend_choice = input("\nSelect LLM backend (1-3, default=1): ").strip()
    
    backend_map = {
        "1": "simple",
        "2": "huggingface", 
        "3": "ollama"
    }
    
    selected_backend = backend_map.get(backend_choice, "simple")
    
    # Initialize RAG system
    rag = EnhancedRAG(llm_backend=selected_backend)
    
    # Check if embeddings already exist
    embeddings_file = "data/tax_embeddings.pkl"
    
    if os.path.exists(embeddings_file):
        print("Loading existing embeddings...")
        rag.load_embeddings(embeddings_file)
    else:
        document_path = "data/income_tax_act_1961.txt"
        if not os.path.exists(document_path):
            print(f"Document not found at {document_path}")
            return
        
        rag.load_document(document_path)
        rag.create_embeddings()
        rag.save_embeddings(embeddings_file)
    
    print(f"\nUsing LLM backend: {rag.llm_backend}")
    print("\n" + "="*60)
    print("RAG Tax Assistant - Ask questions about Income Tax Act 1961")
    print("Type 'quit' to exit")
    print("="*60)
    
    while True:
        question = input("\nYour question: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            break
        
        if not question:
            continue
        
        print("\nSearching for relevant information...")
        try:
            answer = rag.answer_question(question)
            print(f"\nAnswer:\n{answer}")
            
            results = rag.search(question, top_k=3)
            print(f"\nSources (similarity scores):")
            for i, result in enumerate(results, 1):
                print(f"{i}. Similarity: {result['similarity']:.3f}")
                print(f"   Preview: {result['document'][:100]}...")
                print()
                
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    main()
