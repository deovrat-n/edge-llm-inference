# Edge LLM Inference Optimization

Benchmarking LLM inference (TinyLlama 1.1B) on a CPU-constrained environment
simulating edge deployment conditions — Intel i5-8250U, WSL2 Ubuntu, no GPU.

## Results

| Quantization | Threads | Prompt t/s | Generation t/s | Model Size |
|---|---|---|---|---|
| INT8 (Q8_0)  | 2 | 26.38 | 8.05  | 1169 MB |
| INT8 (Q8_0)  | 4 | 44.10 | 9.47  | 1169 MB |
| INT4 (Q4_K_M)| 2 | 37.84 | 12.31 | 667 MB  |
| INT4 (Q4_K_M)| 4 | 37.54 | 16.33 | 667 MB  |

## Key Findings

- INT4 vs INT8 generation: **1.72x faster** (9.47 → 16.33 t/s)
- INT4 vs INT8 model size: **43% smaller** (1169MB → 667MB)
- Prompt throughput peaks at 4 threads for INT8 (44.1 t/s)
- INT4 shows diminishing returns beyond 2 threads on this CPU
  (memory bandwidth bottleneck, not compute)

## Setup
```bash
# Clone and build llama.cpp
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp && cmake -B build -DLLAMA_NATIVE=ON
cmake --build build --config Release -j$(nproc)

# Download models
pip install huggingface_hub
python3 download_models.py

# Run benchmark
python3 benchmark.py
```

## Environment
- CPU: Intel Core i5-8250U @ 1.60GHz
- RAM: 4GB (WSL2 constrained)
- OS: Ubuntu 24.04 (WSL2)
- Backend: CPU only (no GPU)
- llama.cpp build: b8562-c46758d28
- Models: TinyLlama-1.1B-Chat GGUF (TheBloke)
