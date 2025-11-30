from transformers import GPT2Tokenizer

def load_tokenizer(name="gpt2"):
    tok = GPT2Tokenizer.from_pretrained(name)
    tok.pad_token = tok.eos_token
    return tok
