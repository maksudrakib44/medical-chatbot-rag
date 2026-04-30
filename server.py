import sys
import os
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

print("=" * 50)
print("Medical Chatbot RAG Server")
print("=" * 50)
print("Starting server (auto-reload DISABLED)...")
print("")

try:
    from app.main import app
    import uvicorn
    
    print("✓ Modules loaded")
    print("✓ Server starting at http://localhost:8000")
    print("✓ API docs: http://localhost:8000/docs")
    print("=" * 50)
    print("")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=False,  # Disabled to prevent loop
        log_level="info"
    )
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
    input("Press Enter to exit...")
