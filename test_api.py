#!/usr/bin/env python3
"""
Simple test script for Prism Document Deduplication API

This script tests the main functionality of the API with sample documents.
"""

import requests
import json
import time


def test_api():
    """Test the Prism API with sample documents."""
    
    base_url = "http://localhost:8000"
    
    print("🔥 Testing Prism Document Deduplication API")
    print("=" * 50)
    
    # Test 1: Health check
    print("\n1. Testing health check...")
    try:
        response = requests.get(f"{base_url}/health")
        if response.status_code == 200:
            print("✅ Health check passed")
            print(f"   Response: {response.json()}")
        else:
            print(f"❌ Health check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Health check error: {e}")
        return False
    
    # Test 2: Get processing modes
    print("\n2. Testing processing modes...")
    try:
        response = requests.get(f"{base_url}/api/v2/modes")
        if response.status_code == 200:
            print("✅ Processing modes retrieved")
            data = response.json()
            for mode in data['data']:
                print(f"   - {mode['mode']}: {mode['description']}")
        else:
            print(f"❌ Processing modes failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Processing modes error: {e}")
        return False
    
    # Test 3: Document analysis
    print("\n3. Testing document analysis...")
    
    # Sample documents with duplicates
    test_request = {
        "processing_mode": "fast",
        "config": {
            "openai_api_key": "test-key-for-demo",
            "openai_model": "gpt-4",
            "embedding_model": "text-embedding-3-small",
            "reranker_model": "BAAI/bge-reranker-large"
        },
        "documents": [
            {
                "documentId": "doc1",
                "content": "This is a sample document about artificial intelligence and machine learning. AI has revolutionized many industries."
            },
            {
                "documentId": "doc2", 
                "content": "This is a sample document about artificial intelligence and machine learning. AI has revolutionized many industries."
            },
            {
                "documentId": "doc3",
                "content": "The weather is nice today. It's sunny and warm outside."
            },
            {
                "documentId": "doc4",
                "content": "Today's weather is beautiful. The sun is shining and it feels warm."
            }
        ]
    }
    
    try:
        response = requests.post(
            f"{base_url}/api/v2/analyze",
            json=test_request,
            headers={"Content-Type": "application/json"}
        )
        
        if response.status_code == 200:
            print("✅ Document analysis completed")
            result = response.json()
            
            print(f"   Processing time: {result['processing_time']:.2f} seconds")
            print(f"   Success: {result['success']}")
            print(f"   Message: {result['message']}")
            
            if result['data'] and result['data']['data']:
                duplicates = result['data']['data']
                print(f"   Found {len(duplicates)} duplicate pairs:")
                for i, dup in enumerate(duplicates, 1):
                    print(f"     {i}. {dup['documentId1']} ↔ {dup['documentId2']} (score: {dup['score']:.2f})")
                    print(f"        Reason: {dup['reason']}")
            else:
                print("   No duplicates found")
                
        else:
            print(f"❌ Document analysis failed: {response.status_code}")
            print(f"   Response: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Document analysis error: {e}")
        return False
    
    # Test 4: Fast mode endpoint
    print("\n4. Testing fast mode endpoint...")
    try:
        response = requests.post(
            f"{base_url}/api/v2/analyze/fast",
            json=test_request,
            headers={"Content-Type": "application/json"}
        )
        
        if response.status_code == 200:
            print("✅ Fast mode analysis completed")
            result = response.json()
            print(f"   Processing time: {result['processing_time']:.2f} seconds")
        else:
            print(f"❌ Fast mode analysis failed: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"❌ Fast mode analysis error: {e}")
        return False
    
    print("\n" + "=" * 50)
    print("🎉 All API tests completed successfully!")
    return True


def main():
    """Main function."""
    
    print("Starting API tests...")
    print("Make sure the server is running with: python run_server.py")
    time.sleep(1)
    
    success = test_api()
    
    if success:
        print("\n✅ All tests passed! The API is working correctly.")
    else:
        print("\n❌ Some tests failed. Check the server logs for details.")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
