# backend/langsmith_logger.py
import os
import json
import requests

# Replace this with the official LangSmith ingestion endpoint if different.
# If you use the LangSmith SDK (recommended), you can replace this helper.
ENDPOINT = os.environ.get("LANGSMITH_ENDPOINT", "https://api.langsmith.com/v1/events")
API_KEY = os.environ.get("LANGSMITH_API_KEY")

# Minimal send function (synchronous). We intentionally keep it simple.
def send_event(payload: dict):
    """Send a simple JSON payload to LangSmith. Non-fatal on error."""
    if not API_KEY:
        # Not configured — skip logging
        return

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    try:
        r = requests.post(ENDPOINT, headers=headers, json=payload, timeout=5)
        if r.status_code >= 400:
            print("LangSmith logging returned error:", r.status_code, r.text)
    except Exception as e:
        print("LangSmith logging exception:", e)