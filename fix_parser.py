import subprocess, os

LLAMA_BIN = os.path.expanduser("~/llama.cpp/build/bin/llama-cli")
model = os.path.expanduser("~/edge-llm-inference/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf")

cmd = [
    LLAMA_BIN, "-m", model,
    "-p", "Explain transformers in 2 sentences.",
    "-n", "64", "-t", "4", "-c", "512",
    "--seed", "42", "--single-turn",
    "--no-display-prompt", "--no-show-timings", "--perf"
]

out = subprocess.run(cmd, capture_output=True, text=True)

print("=== STDOUT ===")
print(out.stdout)
print("=== STDERR ===")
print(out.stderr)
