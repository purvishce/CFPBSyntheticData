from datasets import load_dataset


dataset = load_dataset("csv", data_files="data/cfpb_complaints.csv")
# Explore columns
print(dataset['train'].column_names)

# Check the first example
print(dataset['train'][0])

# Check dataset size
print(f"Number of complaints: {len(dataset['train'])}")
