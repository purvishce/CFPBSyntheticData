import os
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from utils.config import Config

def load_trained_model():
    print("Loading fine-tuned GPT-2 model from:", Config.output_dir)
    model = GPT2LMHeadModel.from_pretrained(Config.output_dir)
    tokenizer = GPT2Tokenizer.from_pretrained(Config.tokenizer_name)
    tokenizer.pad_token = tokenizer.eos_token

    model.eval()  # inference mode
    return model, tokenizer


def get_dummy_input(tokenizer):
    dummy_text = "Sample test input"
    encoded = tokenizer(
        dummy_text,
        return_tensors="pt",
        padding="max_length",
        max_length=Config.max_length
    )
    return encoded["input_ids"], encoded["attention_mask"]


def export_to_onnx():
    model, tokenizer = load_trained_model()
    input_ids, attention_mask = get_dummy_input(tokenizer)

    onnx_path = os.path.join(Config.output_dir, "model.onnx")
    print("Exporting model to:", onnx_path)

    # Wrap the model in a simple nn.Module to provide a clean forward that disables cache
    class ModelForOnnx(torch.nn.Module):
        def __init__(self, hf_model):
            super().__init__()
            self.hf_model = hf_model

        def forward(self, input_ids, attention_mask):
            outputs = self.hf_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            return outputs.logits

    model_for_onnx = ModelForOnnx(model)

    try:
        torch.onnx.export(
        model_for_onnx,
        (input_ids, attention_mask),   # model inputs
        onnx_path,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        # Latest compatible opset for PyTorch exporter; exporter may bump to 18 internally
        opset_version=18,
        do_constant_folding=True,
        dynamic_axes={
            "input_ids": {0: "batch", 1: "sequence"},
            "attention_mask": {0: "batch", 1: "sequence"},
            "logits": {0: "batch", 1: "sequence"},
        }
        )
    except Exception as err:
        print("ONNX export failed with error:", err)
        print("\nSuggestion: use Hugging Face Optimum's ONNX exporter which handles Transformers internals better.")
        print("Install it via: python -m pip install 'optimum[onnxruntime]' and then run:")
        print("    python -m optimum.exporters.onnx --model models/output_gpt2_fast --feature causal-lm --output models/output_gpt2_fast/model.onnx")
        raise

    print("ONNX model exported successfully!")


if __name__ == "__main__":
    export_to_onnx()
