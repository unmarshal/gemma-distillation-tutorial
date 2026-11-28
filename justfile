export run_dir := env("FOODEXTRACT_RUN", "checkpoints/foodextract")

# Install the Spark's pinned Python environment.
setup:
    uv sync --locked

# Serve the local Gemma 4 A4B teacher in this terminal. Stop with Ctrl-C.
teacher:
    @"${LLAMA_SERVER:-$HOME/git/llama.cpp/build-gpu/bin/llama-server}" \
        -m "${A4B_GGUF:-$HOME/models/gguf/gemma4-26b-a4b/gemma-4-26B-A4B-it-Q8_0.gguf}" \
        --alias gemma4_a4b_q8 --host 127.0.0.1 --port 8080 -ngl 999 \
        --fit off --load-mode dio --flash-attn on -c 2048 -np 1 --jinja --reasoning off

# Ask A4B to label the synthetic captions and save its raw answers.
label:
    @mkdir -p "$run_dir"
    @uv run python label_teacher.py datasets/teacher-captions.jsonl "$run_dir/answers.jsonl"

# Open the review file and resume any existing decisions.
review:
    @if [ ! -f "$run_dir/reviewed.jsonl" ]; then cp -n "$run_dir/answers.jsonl" "$run_dir/reviewed.jsonl"; fi
    @${VISUAL:-${EDITOR:-vi}} "$run_dir/reviewed.jsonl"

# Fine-tune the pinned Gemma 3 student on FoodExtract and reviewed teacher answers.
train:
    @uv run python train.py "$run_dir"

# Grade greedy student predictions against two held-out sets.
evaluate:
    @uv run python score.py "$run_dir/student" --validate --save-predictions "$run_dir/foodextract-predictions.jsonl"
    @uv run python score.py "$run_dir/student" --validate --examples datasets/foodextract-eval-128.jsonl --save-predictions "$run_dir/synthetic-predictions.jsonl"

# Extract food and drink items with the trained student.
[positional-arguments]
run caption:
    @uv run python inference.py "$run_dir/student" "$1"

# Inspect next-token probabilities for a checkpoint and an expected answer.
[positional-arguments]
score *args:
    @uv run python score.py "$@"

fmt:
    nix fmt

check:
    nix fmt -- --check
    nix flake check
