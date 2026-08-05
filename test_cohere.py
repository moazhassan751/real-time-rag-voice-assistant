import cohere
import sys
import os
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("COHERE_API_KEY")
try:
    print("Testing Cohere API Key...")
    co = cohere.Client(api_key=api_key)
    
    docs = ["Hello world", "Goodbye world"]
    response = co.rerank(
        model="rerank-v4.0-pro",
        query="Hello",
        documents=docs,
        top_n=1,
    )
    print("Success! Response:")
    print(response)
except Exception as e:
    print(f"Error: {e}")
    sys.exit(1)
