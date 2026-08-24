import json
import logging
import os
from typing import Dict, Any

import requests
from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import ChatNVIDIA


class ChatNVIDIAModels:
    def __init__(self, api_key: str = None, model: str = "nvidia/nemotron-3-ultra-550b-a55b", temperature: float = 0.7):
        self.api_key = api_key or self.load_env("NVIDIA_API_KEY")
        self.model = model
        self.temperature = temperature

    def load_env(self, key: str = "NVIDIA_API_KEY") -> str:
        """Load environment variable from .env file."""
        load_dotenv()
        return os.getenv(key)

    def llm1(self, prompt: str) -> str:
        """Call nemotron-3-ultra-550b-a55b model (temperature=0)."""
        logging.info(f"Invoking LLM1 (nemotron-3-ultra) with prompt: {prompt}")
        llm = ChatNVIDIA(
            api_key=self.load_env("NVIDIA_API_KEY"),
            model="nvidia/nemotron-3-ultra-550b-a55b",
            temperature=0,
        )
        result = llm.invoke(prompt)
        return result.content

    def llm2(self, prompt: str) -> str:
        """Call nemotron-2-ultra-550b-a55b model (temperature=0.3)."""
        logging.info(f"Invoking LLM2 (nemotron-2-ultra) with prompt: {prompt}")
        llm = ChatNVIDIA(
            api_key=self.load_env("NVIDIA_API_KEY"),
            model="nvidia/nemotron-3.5-content-safety",
            temperature=0.3,
        )
        result = llm.invoke(prompt)
        return result

    def compare_outputs(self, prompt: str) -> Dict[str, Any]:
        """Compare outputs from both models."""
        logging.info(f"Comparing outputs for prompt: {prompt}")
        
        output1 = self.llm1(prompt)
        output2 = self.llm2(prompt)
        
        comparison = {
            "prompt": prompt,
            "llm1": {
                "model": "nvidia/nemotron-3-ultra-550b-a55b",
                "temperature": 0,
                "output": output1,
            },
            "llm2": {
                "model": "nvidia/nemotron-3.5-content-safety",
                "temperature": 0.3,
                "output": output2,
            }
        }
        return comparison


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logging.info("Starting NVIDIA Chat test...")

    prompt = "Hindi Jokes in one line"

    # Create an instance
    chat = ChatNVIDIAModels()

    # Compare outputs from both models
    logging.info("=== Comparing both models ===")
    result = chat.compare_outputs(prompt)
    
    print("\n=== COMPARISON RESULT ===")
    print(json.dumps(result, indent=2))

