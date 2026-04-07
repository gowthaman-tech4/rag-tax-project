import requests
import json
import os

def test_openrouter_api():
    """Test OpenRouter API with proper error handling"""
    
    # Check if API key is set
    api_key = os.getenv("OPENROUTER_API_KEY")
    
    # If no environment variable, try to get it from user input
    if not api_key or api_key == "<OPENROUTER_API_KEY>":
        print("OpenRouter API key not found!")
        print("\nTo use this script:")
        print("1. Get an API key from https://openrouter.ai/")
        print("2. Or enter it now (it won't be saved):")
        
        api_key = input("Enter your OpenRouter API key (or press Enter to skip): ").strip()
        
        if not api_key:
            print("No API key provided. Exiting.")
            return
    
    print(" Testing OpenRouter API...")
    
    try:
        response = requests.post(
            url="https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "HTTP-Referer": "https://github.com/your-repo",  # Optional
                "X-Title": "RAG Tax Assistant",  # Optional
                "Content-Type": "application/json"
            },
            data=json.dumps({
                "model": "openai/gpt-4o-mini",  # Using mini for cost efficiency
                "messages": [
                    {
                        "role": "user",
                        "content": "What is the meaning of life? Keep it brief."
                    }
                ],
                "max_tokens": 100
            })
        )
        
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print(" API call successful!")
            print(f"Response: {result['choices'][0]['message']['content']}")
        else:
            print(f" API call failed: {response.status_code}")
            print(f"Error: {response.text}")
            
    except requests.exceptions.RequestException as e:
        print(f" Network error: {e}")
    except json.JSONDecodeError as e:
        print(f" JSON decode error: {e}")
    except Exception as e:
        print(f" Unexpected error: {e}")

if __name__ == "__main__":
    test_openrouter_api()
