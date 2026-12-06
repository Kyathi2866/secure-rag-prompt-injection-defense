"""Entry point: run the FastAPI server.

Usage:
    python -m secure_rag.main
    # or: uvicorn secure_rag.app:app --reload --port 8000
"""

from __future__ import annotations

import uvicorn

if __name__ == "__main__":
    uvicorn.run("secure_rag.app:app", host="0.0.0.0", port=8000)
