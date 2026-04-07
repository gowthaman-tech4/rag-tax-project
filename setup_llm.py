#!/usr/bin/env python3
"""
Setup script for different LLM backends in the RAG system
"""

import subprocess
import sys
import os

def install_package(package):
    """Install a package using pip"""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print(f"✅ Successfully installed {package}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install {package}: {e}")
        return False

def setup_huggingface():
    """Setup Hugging Face transformers"""
    print("\n🔧 Setting up Hugging Face Transformers...")
    packages = [
        "transformers>=4.30.0",
        "torch>=2.0.0",
        "accelerate",
        "bitsandbytes"  # For quantization
    ]
    
    success = True
    for package in packages:
        if not install_package(package):
            success = False
    
    if success:
        print("\n✅ Hugging Face setup complete!")
        print("\nRecommended models for local inference:")
        print("- microsoft/DialoGPT-small (lightweight)")
        print("- microsoft/DialoGPT-medium (balanced)")
        print("- facebook/opt-125m (very lightweight)")
        print("- EleutherAI/gpt-neo-125M (good quality)")
    else:
        print("\n❌ Some packages failed to install")

def setup_ollama():
    """Setup Ollama"""
    print("\n🔧 Setting up Ollama...")
    
    # Install Python ollama package
    if install_package("ollama"):
        print("\n✅ Python ollama package installed!")
        print("\n📋 Next steps:")
        print("1. Download and install Ollama from: https://ollama.ai/")
        print("2. Pull a model: ollama pull llama2")
        print("3. Or try other models: ollama pull mistral, ollama pull codellama")
        print("\nAvailable models:")
        print("- llama2 (7B parameters)")
        print("- mistral (7B parameters)")
        print("- codellama (7B parameters)")
        print("- phi (3B parameters - very fast)")
    else:
        print("\n❌ Failed to install ollama package")

def setup_simple():
    """Setup simple backend (no additional packages needed)"""
    print("\n✅ Simple backend requires no additional setup!")
    print("This uses basic text matching without LLM generation.")

def main():
    print("🚀 RAG System LLM Setup")
    print("=" * 50)
    print("Choose your LLM backend:")
    print("1. Simple (no LLM) - Fastest, basic text matching")
    print("2. Hugging Face - Local models, good quality")
    print("3. Ollama - Easy local setup, many models")
    print("4. Setup all backends")
    
    choice = input("\nEnter your choice (1-4): ").strip()
    
    if choice == "1":
        setup_simple()
    elif choice == "2":
        setup_huggingface()
    elif choice == "3":
        setup_ollama()
    elif choice == "4":
        setup_simple()
        setup_huggingface()
        setup_ollama()
    else:
        print("Invalid choice. Please run the script again.")
        return
    
    print("\n🎉 Setup complete!")
    print("\nTo run the enhanced RAG system:")
    print("python rag_system_enhanced.py")

if __name__ == "__main__":
    main()



