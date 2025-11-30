import os
import sys
from transformers import GPT2LMHeadModel, Trainer, TrainingArguments

# Ensure project root is on sys.path so `models` and `utils` imports work
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.dataset_loader import ComplaintDataset
from utils.tokenizer_utils import load_tokenizer
from utils.config import Config

def load_data_and_tokenizer():
    print("Loading tokenizer...")
    tokenizer = load_tokenizer(Config.tokenizer_name)

    print("Loading dataset...")
    dataset = ComplaintDataset(
        csv_file=Config.cleaned_csv,
        tokenizer_name=Config.tokenizer_name,
        max_length=Config.max_length
    )
    return dataset, tokenizer


def load_model(tokenizer):
    print("Loading GPT-2 model...")

    model = GPT2LMHeadModel.from_pretrained(Config.model_name)

    # GPT-2 does not have a pad token → we set pad token = eos token
    model.resize_token_embeddings(len(tokenizer))

    return model

def    get_training_arguments():
    return TrainingArguments(
        output_dir=Config.output_dir,
        per_device_train_batch_size=Config.batch_size,
        num_train_epochs=Config.epochs,
        learning_rate=Config.learning_rate,
        logging_steps=50,
        save_steps=500,
        save_total_limit=2,
        fp16=True,   # auto mixed-precision (saves GPU memory)
        report_to="none"  # disable wandb
    )

def main():
    # Load dataset and tokenizer
    dataset, tokenizer = load_data_and_tokenizer()

    # Initialize GPT-2 model
    model = load_model(tokenizer)

    # Prepare training arguments
    training_args = get_training_arguments()

    # Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        tokenizer=tokenizer
    )

    print("Starting training...")
    trainer.train()
    print("Training complete!")

    # Save final model
    trainer.save_model(Config.output_dir)
    print(f"Model saved to {Config.output_dir}")

if __name__ == "__main__":
    main()
