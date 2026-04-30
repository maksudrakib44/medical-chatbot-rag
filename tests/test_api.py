import requests
import json
import time

BASE_URL = "http://localhost:8000"

def test_health():
    """Test health endpoint"""
    try:
        response = requests.get(f"{BASE_URL}/health")
        print(f"✓ Health Status: {response.json()}")
        return True
    except Exception as e:
        print(f"✗ Health check failed: {e}")
        return False

def test_upload_pdf():
    """Test PDF upload"""
    try:
        # Create a test PDF file if none exists
        import os
        test_pdf = "data/test_medical.pdf"
        
        if not os.path.exists(test_pdf):
            print("⚠ No test PDF found. Please upload a PDF manually via /docs")
            return False
        
        with open(test_pdf, "rb") as f:
            files = {"file": (test_pdf, f, "application/pdf")}
            response = requests.post(f"{BASE_URL}/upload-pdf", files=files)
            print(f"✓ Upload Response: {response.json()}")
            return True
    except Exception as e:
        print(f"✗ Upload failed: {e}")
        return False

def test_query():
    """Test query endpoint"""
    test_questions = [
        "What are the symptoms of diabetes?",
        "How is hypertension treated?",
        "What should I do in an emergency?"
    ]
    
    for question in test_questions:
        print(f"\n{'='*50}")
        print(f"Question: {question}")
        print(f"{'='*50}")
        
        query = {
            "question": question,
            "top_k": 3,
            "include_sources": True
        }
        
        try:
            start_time = time.time()
            response = requests.post(f"{BASE_URL}/query", json=query)
            elapsed = time.time() - start_time
            
            if response.status_code == 200:
                result = response.json()
                print(f"\nAnswer: {result['answer']}")
                print(f"\nProcessing Time: {result['processing_time']:.2f} seconds")
                print(f"API Response Time: {elapsed:.2f} seconds")
                print(f"\nSources Found: {len(result['sources'])}")
                
                for i, source in enumerate(result['sources'], 1):
                    print(f"\nSource {i} (Score: {source['score']:.2f}):")
                    print(f"  {source['text'][:150]}...")
            else:
                print(f"✗ Error: {response.status_code} - {response.text}")
                
        except Exception as e:
            print(f"✗ Query failed: {e}")

def test_stats():
    """Test stats endpoint"""
    try:
        response = requests.get(f"{BASE_URL}/stats")
        print(f"\n✓ Stats: {json.dumps(response.json(), indent=2)}")
        return True
    except Exception as e:
        print(f"✗ Stats check failed: {e}")
        return False

if __name__ == "__main__":
    print("=" * 50)
    print("Medical Chatbot API Test Suite")
    print("=" * 50)
    
    # Run tests
    if test_health():
        print("\n✓ Server is running")
        
        print("\n--- Testing Stats ---")
        test_stats()
        
        print("\n--- Testing Query ---")
        test_query()
        
        print("\n--- To upload a PDF ---")
        print("1. Open http://localhost:8000/docs")
        print("2. Use /upload-pdf endpoint")
        print("3. Upload a medical PDF")
        print("4. Then run this test again")
    else:
        print("\n✗ Server is not running. Start it with: python app/main.py")