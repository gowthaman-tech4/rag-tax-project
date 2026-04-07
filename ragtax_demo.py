import os
import PyPDF2
import json
from pathlib import Path

def extract_pdf_text(pdf_path):
    """Extract text from PDF file"""
    text = ""
    try:
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page_num in range(len(pdf_reader.pages)):
                page = pdf_reader.pages[page_num]
                text += page.extract_text() + "\n"
    except Exception as e:
        print(f"Error extracting text from PDF: {e}")
    return text

def save_text_to_file(text, output_path):
    """Save extracted text to a text file"""
    with open(output_path, 'w', encoding='utf-8') as file:
        file.write(text)

def main():
    # Path to your PDF file
    pdf_path = r"C:\Users\Pugazhendhi\Downloads\income-tax-act-1961-as-amended-by-finance-act-2025.pdf"
    
    # Check if PDF exists
    if not os.path.exists(pdf_path):
        print(f"PDF file not found at: {pdf_path}")
        return
    
    print("Extracting text from PDF...")
    text = extract_pdf_text(pdf_path)
    
    if text:
        # Save to data directory
        os.makedirs("data", exist_ok=True)
        output_path = "data/income_tax_act_1961.txt"
        save_text_to_file(text, output_path)
        print(f"Text extracted and saved to: {output_path}")
        print(f"Total characters extracted: {len(text)}")
        
        # Show first 500 characters as preview
        print("\nPreview of extracted text:")
        print("-" * 50)
        print(text[:500] + "..." if len(text) > 500 else text)
    else:
        print("No text could be extracted from the PDF")

if __name__ == "__main__":
    main()
