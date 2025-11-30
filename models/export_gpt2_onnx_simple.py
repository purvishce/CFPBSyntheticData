from transformers import GPT2Tokenizer, GPT2LMHeadModel
from optimum.onnxruntime import ORTModelForCausalLM


def main():
    model_name = "gpt2"

    print("Loading tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)

    print("Loading model...")
    model = GPT2LMHeadModel.from_pretrained(model_name)

    print("Exporting to ONNX (this can take a while)...")
    try:
        ort_model = ORTModelForCausalLM.from_pretrained(
            model_name,
            export=True,
            file_name="gpt2_model.onnx"
        )
        print("Saved to gpt2_model.onnx!")
    except Exception as e:
        print("Export failed:", e)
        raise


if __name__ == "__main__":
    main()
