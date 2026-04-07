import os
import json
import pickle
from typing import List, Dict, Any
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import re

class SimpleRAG:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        """Initialize the RAG system with a sentence transformer model"""
        self.model = SentenceTransformer(model_name)
        self.documents = []
        self.embeddings = None
        self.chunk_size = 500  # Characters per chunk
        self.chunk_overlap = 50  # Overlap between chunks
        
    def load_document(self, file_path: str):
        """Load and chunk the document"""
        print(f"Loading document from {file_path}...")
        with open(file_path, 'r', encoding='utf-8') as file:
            text = file.read()
        
        # Clean and chunk the text
        chunks = self._chunk_text(text)
        self.documents = chunks
        print(f"Document loaded and chunked into {len(chunks)} pieces")
        
    def _chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks"""
        # Clean the text
        text = re.sub(r'\s+', ' ', text)  # Replace multiple whitespace with single space
        text = text.strip()
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            # Try to break at sentence boundary
            if end < len(text):
                # Look for sentence endings within the last 100 characters
                sentence_end = text.rfind('.', start, end)
                if sentence_end > start + self.chunk_size // 2:
                    end = sentence_end + 1
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # Move start position with overlap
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
        
        # Encode the query
        query_embedding = self.model.encode([query])
        
        # Calculate similarities
        similarities = cosine_similarity(query_embedding, self.embeddings)[0]
        
        # Get top-k most similar documents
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
        """Answer a question using retrieved context"""
        # Search for relevant documents
        results = self.search(question, top_k=context_chunks)
        
        if not results:
            return "I couldn't find relevant information to answer your question."
        
        # Combine context from top results
        context = "\n\n".join([result['document'] for result in results])
        
        # Simple answer generation (you can replace this with a more sophisticated LLM)
        answer = self._generate_simple_answer(question, context)
        
        return answer
    
    def _generate_simple_answer(self, question: str, context: str) -> str:
        """Generate a simple answer based on context"""
        # This is a basic implementation - you can enhance this with a proper LLM
        lines = context.split('\n')
        relevant_lines = []
        
        # Look for lines that might contain the answer
        question_words = question.lower().split()
        
        for line in lines:
            line_lower = line.lower()
            if any(word in line_lower for word in question_words if len(word) > 3):
                relevant_lines.append(line.strip())
        
        if relevant_lines:
            # Return the most relevant lines (limit to avoid too long responses)
            answer = '\n'.join(relevant_lines[:5])
            return f"Based on the Income Tax Act 1961:\n\n{answer}"
        else:
            return f"Here's the relevant information from the Income Tax Act 1961:\n\n{context[:1000]}..."

def main():
    # Initialize RAG system
    rag = SimpleRAG()
    
    # Check if embeddings already exist
    embeddings_file = "data/tax_embeddings.pkl"
    
    if os.path.exists(embeddings_file):
        print("Loading existing embeddings...")
        rag.load_embeddings(embeddings_file)
    else:
        # Load document and create embeddings
        document_path = "data/income_tax_act_1961.txt"
        if not os.path.exists(document_path):
            print(f"Document not found at {document_path}")
            return
        
        rag.load_document(document_path)
        rag.create_embeddings()
        rag.save_embeddings(embeddings_file)
    
    # Interactive Q&A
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
            
            # Show source information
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
