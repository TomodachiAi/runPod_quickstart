# src/handler.py
import runpod
from vllm import LLM, SamplingParams
import os

# Model configuration - uses network volume for caching
MODEL_NAME = os.getenv("MODEL_NAME", "cyankiwi/Hermes-4-70B-AWQ-8bit")

llm = None


def load_model():
    global llm
    if llm is None:
        print(f"Loading model: {MODEL_NAME}")
        print(f"HF Cache dir: {os.getenv('HF_HOME', 'default')}")

        llm = LLM(
            model=MODEL_NAME,
            quantization="awq",  # AWQ 8-bit still uses "awq"
            gpu_memory_utilization=0.90,
            max_model_len=8192,
            trust_remote_code=True,
            # Download to network volume location
            download_dir=os.getenv("HF_HOME", None),
        )
        print("Model loaded successfully!")
    return llm


def handler(event):
    """
    Handler for Hermes 4 70B inference.
    """
    print("Worker received request")

    model = load_model()

    input_data = event.get("input", {})
    prompt = input_data.get("prompt", "")

    if not prompt:
        return {"error": "No prompt provided"}

    # Sampling parameters with defaults
    sampling_params = SamplingParams(
        max_tokens=input_data.get("max_tokens", 512),
        temperature=input_data.get("temperature", 0.7),
        top_p=input_data.get("top_p", 0.9),
        top_k=input_data.get("top_k", -1),
        stop=input_data.get("stop", None),
    )

    print(f"Generating response...")
    outputs = model.generate([prompt], sampling_params)

    generated_text = outputs[0].outputs[0].text

    return {
        "generated_text": generated_text,
        "finish_reason": outputs[0].outputs[0].finish_reason,
        "usage": {
            "prompt_tokens": len(outputs[0].prompt_token_ids),
            "completion_tokens": len(outputs[0].outputs[0].token_ids),
        }
    }


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})