class Config:
    cleaned_csv = "data/clean_cfpb_5k.csv"
    tokenizer_name = "gpt2"
    model_name = "gpt2"
    max_length = 128
    output_dir = "models/output_gpt2_fast"
    batch_size = 16
    epochs = 3
    learning_rate = 5e-5
    fp16 = True  # Use mixed precision training
    
    
    