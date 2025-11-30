import os
import sys
import gradio as gr
import onnxruntime as ort
from transformers import GPT2Tokenizer
import torch
import numpy as np

# Ensure project root is on sys.path so `utils` imports succeed when running the module
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.config import Config

# Lazy-loaded session and tokenizer to avoid heavy work at import time
session = None
tokenizer = None



def generate_complaint(prompt_text, max_length=Config.max_length):
    # Encode prompt
    global session, tokenizer
    if session is None:
        # Initialize ONNX session lazily
        onnx_model_path = f"{Config.output_dir}/model_quant.onnx"
        try:
            session = ort.InferenceSession(onnx_model_path, providers=["CPUExecutionProvider"])
        except Exception as e:
            raise RuntimeError(f"Unable to load ONNX model at {onnx_model_path}: {e}")
    if tokenizer is None:
        tokenizer = GPT2Tokenizer.from_pretrained(Config.output_dir)
        tokenizer.pad_token = tokenizer.eos_token
    inputs = tokenizer(prompt_text, return_tensors="np", padding="max_length", truncation=True, max_length=max_length)

    input_ids = inputs["input_ids"].astype(np.int64)
    attention_mask = inputs["attention_mask"].astype(np.int64)

    # ONNX inference
    # Build input feed depending on required ONNX inputs
    feed = {"input_ids": input_ids, "attention_mask": attention_mask}
    required_input_names = [i.name for i in session.get_inputs()]
    if "position_ids" in required_input_names and "position_ids" not in feed:
        # position ids: 0..seq_len-1 repeated for batch size, dtype int64
        batch_size, seq_len = input_ids.shape
        position_ids = np.arange(seq_len, dtype=np.int64)[None, :].repeat(batch_size, axis=0)
        feed["position_ids"] = position_ids

    outputs = session.run(None, feed)
    logits = outputs[0]

    # Greedy decode
    predicted_ids = np.argmax(logits, axis=-1)[0]
    generated_text = tokenizer.decode(predicted_ids, skip_special_tokens=True)

    return generated_text


iface = gr.Interface(
    fn=generate_complaint,
    inputs=[
        gr.Textbox(lines=2, placeholder="Enter prompt with PRODUCT/ISSUE metadata", label="Prompt")
    ],
    outputs=[
        gr.Textbox(label="Generated Complaint", lines=5, placeholder="The generated complaint will appear here...",
    interactive=False)  # Set True if user can edit it)
    ],
    title="CFPB Synthetic Complaint Generator",
    description="Enter a product/issue prompt and generate synthetic complaint text."
)

if __name__ == "__main__":
    iface.launch()
