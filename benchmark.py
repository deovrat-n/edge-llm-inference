import subprocess, json, os, time

LLAMA_BENCH = os.path.expanduser("~/llama.cpp/build/bin/llama-bench")
MODELS = {
    "INT8 (Q8_0)": os.path.expanduser("~/edge-llm-inference/models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf"),
    "INT4 (Q4_K_M)": os.path.expanduser("~/edge-llm-inference/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"),
}
THREAD_CONFIGS = [2, 4]

results = []
os.makedirs("results", exist_ok=True)

for quant_name, model_path in MODELS.items():
    for threads in THREAD_CONFIGS:
        print(f"\nRunning: {quant_name} | threads={threads}")
        log_file = "results/tmp_run.log"
        cmd = (f'{LLAMA_BENCH} -m {model_path} '
               f'-t {threads} '
               f'-p 512 -n 128 '
               f'-r 3 '
               f'-o jsonl > {log_file} 2>&1')

        t0 = time.perf_counter()
        os.system(cmd)
        elapsed = time.perf_counter() - t0

        tps_prompt = 0.0
        tps_gen = 0.0
        model_size_mb = 0.0

        with open(log_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                    model_size_mb = round(d.get("model_size", 0) / 1e6, 1)
                    if d.get("n_prompt", 0) > 0 and d.get("n_gen", 0) == 0:
                        tps_prompt = round(d.get("avg_ts", 0), 2)
                    if d.get("n_gen", 0) > 0 and d.get("n_prompt", 0) == 0:
                        tps_gen = round(d.get("avg_ts", 0), 2)
                except:
                    pass

        result = {
            "quant": quant_name,
            "threads": threads,
            "prompt_tps": tps_prompt,
            "generation_tps": tps_gen,
            "latency_s": round(elapsed, 2),
            "model_size_mb": model_size_mb,
        }
        results.append(result)
        print(f"  prompt={tps_prompt} t/s | gen={tps_gen} t/s | size={model_size_mb}MB")

with open("results/benchmark_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("\n=== FINAL SUMMARY ===")
print(f"{'Model':<15} {'Threads':<10} {'Prompt t/s':<14} {'Gen t/s':<12} {'Size MB'}")
print("-" * 60)
for r in results:
    print(f"{r['quant']:<15} {r['threads']:<10} {r['prompt_tps']:<14} {r['generation_tps']:<12} {r['model_size_mb']}")

print("\nSaved to results/benchmark_results.json")
