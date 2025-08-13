#!/usr/bin/env python3
"""
Prism Document Deduplication Service - Development Server

Simple script to start the development server.
"""

import os
import sys
import uvicorn
from pathlib import Path

# Add src to Python path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))   # Insert src_path at the beginning of sys.path


def main():
    """Start the development server."""
    # Set environment variables
    os.environ.setdefault("ENVIRONMENT", "development") # os.environ.setdefault means if the key is not already set, it will set it to the value provided
    
    # Start server
    uvicorn.run(
        "src.api.v2.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
        reload_dirs=["src"]
    )


if __name__ == "__main__":
    main()
