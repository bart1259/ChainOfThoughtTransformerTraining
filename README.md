# Chain of Thought (CoT) Transformer Training

This repo contains the code used to train a chain of thought transformer model on synthetic integer arithmetic tasks.

You can download the model on [Hugging Face](https://huggingface.co/bart1259/MiniCOTMath) and use it as follows:
```py
from transformers import pipeline

pipe = pipeline(
    "text-generation", model="bart1259/MiniCOTMath"
)
print(pipe("Input: (5 + 5)\n", max_new_tokens=100)[0]["generated_text"])
```

## Training

```
uv sync
uv run jupyter nbconvert --to script ./model/train.ipynb
uv run jupyter nbconvert --to script ./model/evals.ipynb

# If running locally:
uv run --env-file .hyperparameters -- python ./model/train.py
uv run --env-file .hyperparameters -- python ./model/evals.py

# If on a SLURM cluster:
sbatch -G 1 --time=72:00:00 train.sh .hyperparameters
```