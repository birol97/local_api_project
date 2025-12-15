from fastapi import FastAPI
from pydantic import BaseModel
from typing import Any
import requests
import json

class TransactionRequest(BaseModel):
    transaction_json: Any

app = FastAPI(title="Sui Transaction Explainer API")

OLLAMA_URL = "http://localhost:11434/api/generate"

@app.post("/explain")
def explain_transaction(req: TransactionRequest):
    try:
        # Convert JSON to string
        transaction_str = json.dumps(req.transaction_json)

        # Structured prompt for Qwen2.5: keep it short, step-by-step, and force English
        prompt = f"""
You are a blockchain explainer AI. Respond in **plain English only**, no other language. 

Explain the following Sui transaction clearly for someone with no technical background. 
Do not translate anything into Chinese.

Steps:
1. Who sent what to whom.
2. Transfers, staking, object creations, or deletions.
3. Balance changes.
4. Use arrows for transfers, e.g., Sender → Recipient.
5.Displays human-readable summaries such as:
“Alice transferred NFT #1234 to Bob.”
“2 new objects were created.”
“Gas used: 0.015 SUI.”

Transaction JSON:
{transaction_str}

Give a concise, clear explanation in English.
"""

        payload = {
            "model": "qwen2.5:7b",
            "prompt": prompt,
            "stream": False
        }

        response = requests.post(OLLAMA_URL, json=payload)
        response.raise_for_status()
        data = response.json()

        explanation = data.get("response") or "No response from model"

        return {"explanation": explanation}

    except requests.RequestException as e:
        return {"error": f"Failed to reach Ollama API: {e}"}
    except Exception as e:
        return {"error": str(e)}
