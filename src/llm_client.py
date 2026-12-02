"""Offline-first chat-completion client."""
import os
import time
import mock_llm

BASE_DELAY = 0.05
URL = "https://openrouter.ai/api/v1/chat/completions"


def call_llm(messages: list[dict], temperature: float = 0.0, max_tokens: int = 300) -> dict:
    """Call mock_llm or an authorized live endpoint, retrying 429 only."""
    mode = os.getenv("LLM_MODE", "mock").lower()
    payload = {"model":"openai/gpt-4o-mini","messages":messages,"temperature":temperature,"max_tokens":max_tokens}
    if mode == "live":
        import requests
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("LLM_MODE=live requires OPENROUTER_API_KEY")
        headers={"Authorization":f"Bearer {api_key}","Content-Type":"application/json"}
        post=requests.post
    else:
        headers={"Authorization":"Bearer mock-token","Content-Type":"application/json"}
        post=mock_llm.post
    for attempt in range(3):
        response=post(URL,headers=headers,json=payload,timeout=30)
        if response.status_code==429:
            if attempt==2:
                raise RuntimeError("Rate limited after 3 attempts")
            time.sleep(BASE_DELAY*(2**attempt))
            continue
        if response.status_code!=200:
            raise RuntimeError(f"LLM HTTP {response.status_code}: {response.text}")
        body=response.json()
        choice=body["choices"][0]
        return {"content":choice["message"]["content"],"finish_reason":choice["finish_reason"]}
    raise RuntimeError("LLM request failed")
