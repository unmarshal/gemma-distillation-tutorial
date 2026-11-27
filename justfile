model := "google/gemma-3-270m-it"
model_revision := "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3"
dataset := "mrdbourke/FoodExtract-1k"
dataset_revision := "444b184ce8ae14735f2b8043359f87ddb4b8e3ef"

# Fetch the pinned Gemma model and FoodExtract training dataset.
download:
    hf download {{model}} --revision {{model_revision}} --exclude .gitattributes --local-dir models/{{model}}
    hf download {{dataset}} --repo-type dataset --revision {{dataset_revision}} --exclude .gitattributes --local-dir datasets/FoodExtract-1k

# Create or sync the Spark's Python environment from uv.lock.
setup:
    uv sync --locked

fmt:
    nix fmt

check:
    nix fmt -- --check
    nix flake check
