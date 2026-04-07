import os
import json
import pickle
import requests
from typing import List, Dict, Any
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import re

class RAGWithOpenRouter:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        """Initialize RAG system with OpenRouter API integration"""
        self.model = SentenceTransformer(model_name)
        self.documents = []
        self.embeddings = None
        self.chunk_size = 500
        self.chunk_overlap = 50
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        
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
    
    def answer_with_openrouter(self, question: str, context_chunks: int = 3) -> str:
        """Answer using OpenRouter API with retrieved context"""
        if not self.api_key:
            return "❌ OpenRouter API key not found. Please set OPENROUTER_API_KEY environment variable."
        
        # Search for relevant documents
        results = self.search(question, top_k=context_chunks)
        
        if not results:
            return "I couldn't find relevant information to answer your question."
        
        # Combine context from top results
        context = "\n\n".join([result['document'] for result in results])
        
        # Create prompt for OpenRouter
        prompt = f"""You are a tax expert assistant. Based on the following context from the Income Tax Act 1961, answer the user's question accurately and concisely.

Context from Income Tax Act 1961:
{context[:2000]}

Question: {question}

Answer:"""
        
        try:
            response = requests.post(
                url="https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "HTTP-Referer": "https://github.com/rag-tax-assistant",
                    "X-Title": "RAG Tax Assistant",
                    "Content-Type": "application/json"
                },
                data=json.dumps({
                    "model": "openai/gpt-4o-mini",  # Cost-effective model
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    "max_tokens": 500,
                    "temperature": 0.3
                })
            )
            
            if response.status_code == 200:
                result = response.json()
                return result['choices'][0]['message']['content']
            else:
                return f"❌ API Error: {response.status_code} - {response.text}"
                
        except Exception as e:
            return f"❌ Error calling OpenRouter API: {e}"
    
    def answer_simple(self, question: str, context_chunks: int = 3) -> str:
        """Simple answer without API (fallback)"""
        results = self.search(question, top_k=context_chunks)
        
        if not results:
            return "I couldn't find relevant information to answer your question."
        
        context = "\n\n".join([result['document'] for result in results])
        
        # Simple text matching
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
    print("🚀 RAG Tax Assistant with OpenRouter API")
    print("=" * 50)
    
    # Initialize RAG system
    rag = RAGWithOpenRouter()
    
    # Check if embeddings exist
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
    
    # Check API key
    if rag.api_key:
        print("✅ OpenRouter API key found - using AI-powered answers")
        use_api = True
    else:
        print("⚠️  No OpenRouter API key - using simple text matching")
        use_api = False
    
    print("\n" + "="*60)
    print("Ask questions about Income Tax Act 1961")
    print("Type 'quit' to exit")
    print("="*60)
    
    while True:
        question = input("\nYour question: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            break
        
        if not question:
            continue
        
        print("\nSearching for relevant information...")
        
        if use_api:
            answer = rag.answer_with_openrouter(question)
        else:
            answer = rag.answer_simple(question)
        
        print(f"\nAnswer:\n{answer}")
        
        # Show sources
        results = rag.search(question, top_k=3)
        print(f"\nSources (similarity scores):")
        for i, result in enumerate(results, 1):
            print(f"{i}. Similarity: {result['similarity']:.3f}")
            print(f"   Preview: {result['document'][:100]}...")
            print()

if __name__ == "__main__":
    main()





