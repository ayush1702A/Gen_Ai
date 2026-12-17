# Experiment No. 5: Implementing Transformer-based Text Generation

from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch

# 1. Load pre-trained GPT-2 tokenizer and model
model_name = "gpt2"
tokenizer = GPT2Tokenizer.from_pretrained(model_name)
model = GPT2LMHeadModel.from_pretrained(model_name)
model.eval()

# 2. Encode input prompt
prompt = "Generative Artificial Intelligence is transforming software engineering by"
input_ids = tokenizer.encode(prompt, return_tensors="pt")

# 3. Generate continuation using Nucleus (Top-p) Sampling
torch.manual_seed(42)
with torch.no_grad():
    output_ids = model.generate(
        input_ids,
        max_length=65,
        num_return_sequences=1,
        temperature=0.8,
        top_p=0.92,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )

generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
print("Prompt:", prompt)
print("-" * 60)
print("Generated Text:\n" + generated_text)
