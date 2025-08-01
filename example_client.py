#!/usr/bin/env python3
"""
Example client for Prism Document Deduplication Service

Demonstrates how to use the API to analyze documents for duplicates.
"""

import requests
import json
import time
from typing import List, Dict, Any


class PrismClient:
    """Simple client for Prism API."""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        """Initialize client with base URL."""
        self.base_url = base_url.rstrip('/')
        self.session = requests.Session()
    
    def analyze_documents(
        self,
        documents: List[Dict[str, Any]],
        processing_mode: str = "default",
        api_key: str = "demo-key"
    ) -> Dict[str, Any]:
        """
        Analyze documents for duplicates.
        
        Args:
            documents: List of documents with documentId and content
            processing_mode: Processing mode (default, fast, robust)
            api_key: API key for embedding service
            
        Returns:
            Analysis result
        """
        request_data = {
            "processing_mode": processing_mode,
            "config": {
                "embedding_api_key": api_key
            },
            "documents": documents
        }
        
        response = self.session.post(
            f"{self.base_url}/api/v2/analyze",
            json=request_data,
            timeout=300  # 5 minutes timeout
        )
        
        response.raise_for_status()
        return response.json()
    
    def get_processing_modes(self) -> Dict[str, Any]:
        """Get available processing modes."""
        response = self.session.get(f"{self.base_url}/api/v2/modes")
        response.raise_for_status()
        return response.json()
    
    def health_check(self) -> Dict[str, Any]:
        """Check service health."""
        response = self.session.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()


def main():
    """Demonstrate API usage."""
    print("Prism Document Deduplication Service - Example Client")
    print("=" * 60)
    
    # Initialize client
    client = PrismClient()
    
    # Check service health
    try:
        health = client.health_check()
        print(f"✓ Service is healthy: {health['status']}")
    except Exception as e:
        print(f"✗ Service health check failed: {e}")
        print("Make sure the service is running with: python run_server.py")
        return
    
    # Get available processing modes
    try:
        modes = client.get_processing_modes()
        print(f"\n📋 Available processing modes:")
        for mode in modes['data']:
            print(f"  • {mode['mode']}: {mode['description']}")
    except Exception as e:
        print(f"✗ Failed to get processing modes: {e}")
    
    # Example documents
    documents = [
        {
            "documentId": "contract_v1",
            "content": """
            This Software License Agreement ("Agreement") is entered into between 
            Company A and Company B. The software shall be used only for internal 
            business purposes. The license term is for one year from the effective date.
            """.strip()
        },
        {
            "documentId": "contract_v2", 
            "content": """
            This Software License Agreement ("Agreement") is entered into between 
            Company A and Company B. The software shall be used only for internal 
            business purposes. The license term is for one year from the effective date.
            Payment is due within 30 days.
            """.strip()
        },
        {
            "documentId": "different_doc",
            "content": """
            This is a completely different document about weather patterns. 
            The atmospheric conditions have been changing significantly over 
            the past decade due to climate change.
            """.strip()
        },
        {
            "documentId": "similar_contract",
            "content": """
            This Software License Agreement is between Company A and Company B.
            The software may only be used for internal business operations.
            The license is valid for twelve months from the signing date.
            """.strip()
        }
    ]
    
    print(f"\n📄 Analyzing {len(documents)} documents...")
    
    # Test different processing modes
    modes_to_test = ["fast", "default", "robust"]
    
    for mode in modes_to_test:
        print(f"\n🔍 Testing {mode.upper()} mode:")
        
        try:
            start_time = time.time()
            result = client.analyze_documents(documents, processing_mode=mode)
            end_time = time.time()
            
            if result['success']:
                analysis = result['data']
                duplicates = analysis['duplicates']
                
                print(f"  ✓ Processing completed in {end_time - start_time:.2f}s")
                print(f"  ✓ Server processing time: {analysis['processing_time']:.2f}s")
                print(f"  ✓ Found {len(duplicates)} duplicate pairs")
                
                if duplicates:
                    print("  📋 Duplicate pairs found:")
                    for i, dup in enumerate(duplicates, 1):
                        print(f"    {i}. {dup['documentId1']} ↔ {dup['documentId2']}")
                        print(f"       Similarity: {dup['score']:.3f}")
                        print(f"       Reason: {dup['reason']}")
                else:
                    print("  ℹ️  No duplicates found")
            else:
                print(f"  ✗ Analysis failed: {result.get('message', 'Unknown error')}")
                
        except Exception as e:
            print(f"  ✗ Error during {mode} analysis: {e}")
    
    print(f"\n✅ Example completed!")
    print("\nTip: You can modify the documents list above to test with your own content.")


if __name__ == "__main__":
    main()
