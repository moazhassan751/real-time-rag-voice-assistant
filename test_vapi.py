import requests
import json
import time

url = "http://127.0.0.1:8000/api/vapi/chat"

payload = {
    "message": {
        "type": "tool-calls",
        "call": {
            "id": "test-call-id-123",
            "assistantOverrides": {
                "variableValues": {
                    "user_id": "test-user-id"
                }
            }
        },
        "toolCalls": [
            {
                "id": "tool-call-id-456",
                "function": {
                    "name": "query_rag",
                    "arguments": {
                        "transcript": "Tell me about my core skills."
                    }
                }
            }
        ]
    }
}

headers = {
    "Content-Type": "application/json"
}

start_time = time.time()
print("Sending test request to FastAPI Vapi endpoint...")
try:
    response = requests.post(url, json=payload, headers=headers)
    elapsed = time.time() - start_time
    print(f"Status Code: {response.status_code}")
    print(f"Latency: {elapsed:.2f} seconds")
    
    if response.status_code == 200:
        print("\nResponse Body:")
        print(json.dumps(response.json(), indent=2))
    else:
        print(f"\nError: {response.text}")
except Exception as e:
    print(f"Failed to connect: {e}")
