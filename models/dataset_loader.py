import pandas as pd
from torch.utils.data import Dataset
from transformers import GPT2Tokenizer
class ComplaintDataset(Dataset):
    """
    PyTorch Dataset for CFPB complaints
    """
    def __init__(self, csv_file, tokenizer_name="gpt2", max_length=256):
        # Load CSV
        self.df = pd.read_csv(csv_file)
        print(f"Loaded {len(self.df)} cleaned complaints.")

        # Initialize tokenizer
        self.tokenizer = GPT2Tokenizer.from_pretrained(tokenizer_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token  # GPT-2 has no PAD token

        self.max_length = max_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # Get one row of text
        text = str(self.df.iloc[idx]["clean_text"])

        # Tokenize
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )

        # Return input_ids and attention_mask
        input_ids = encoding["input_ids"].squeeze()
        attention_mask = encoding["attention_mask"].squeeze()
        # For causal language modeling with GPT-2, labels are the input ids
        labels = input_ids.clone()

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }

