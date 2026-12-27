# ShrinkItDown

Tool calling with quantized models on the 2 GB Arduino UNO Q

[Author name]  |  [Affiliation or independent researcher]  |  [Date]

## Abstract

Background. Small language models on low-memory Linux boards could enable offline device control without cloud services.

Objective. This study tests whether 4-bit weight quantization keeps simulated tool-calling accuracy within five percentage points of the uncompressed model on a 2 GB Arduino UNO Q, and compares standard and calibrated 4-bit compression.

Methods. One 16-bit checkpoint yields 8-bit, standard 4-bit, and calibrated 4-bit variants under fixed prompts, decoding settings, and simulated room controls. General tool tasks and a laptop model are reported separately.

Findings. [Empty pending measurements. Exclude screening runs from the primary analysis.]

Conclusion. [Empty pending evaluation and uncertainty analysis.]

## 1. Introduction

Affordable Linux boards offer limited memory for local language models. Quantization cuts weight precision to save memory and storage, but may disrupt structured tool calls. This independent study tests that tradeoff on a 2 GB Arduino UNO Q [9]. The main track compares one model before and after compression on simulated room controls, while a secondary track explores a tiny laptop-trained model. The study uses existing hardware and no paid compute.

## 2. Related Work

GPTQ and AWQ use calibration data to guide low-bit weight compression [5][6]. Quantization Error Propagation addresses errors that accumulate across layers [1]. LittleBit couples low-rank factorization with quantization-aware training [2]. Elastic Latent Recurrence offers another tradeoff by reusing layers at additional computational cost [3]. These approaches motivate testing which gains carry over to smaller models on a CPU.

Prior work on in-vehicle function calling combines pruning, tuning, and quantization [4]. To isolate compression, this study compares variants from one checkpoint. TinyStories motivates a second experiment with training on a narrow domain [7]. Whether a tiny model can reliably select tools and supply their arguments remains an empirical question.

## 3. Research Questions

RQ1. Does the calibrated 4-bit model complete at least 80% of supported requests while losing at most five percentage points against its 16-bit reference?

RQ2. How does calibration change task accuracy at the same 4-bit precision?

RQ3. Which eligible variants offer the best tradeoffs among peak memory, model file size, and median latency?

RQ4. What does a small model trained from scratch learn about unseen room requests?

## 4. Experimental Methods

### 4.1 Hardware and Candidate Model

Board runs use the four-core Arm Debian 13 Linux processor on an Arduino UNO Q, separate from its microcontroller [9]. Initial read-only checks showed 1,738 MiB of total memory. Laptop work runs separately with about 7 GiB of memory. SmolLM2-135M-Instruct is the first screening candidate, although its card lists function calling only for the 1.7B model [8]. Failed candidates will be logged before screening alternatives.

### 4.2 Compression and Training

All quantized variants start from one 16-bit checkpoint. Using llama.cpp tools, we generate 8-bit, standard 4-bit, and calibrated 4-bit versions, computing weight importance on calibration text disjoint from development and test cases [10]. Calibrated 4-bit versus 16-bit is the primary test. Separately, the study targets a C/C++ model with 0.5–2 million parameters for pretraining and tuning on the laptop with resumable checkpoints.

### 4.3 Tasks, Scoring, and Uncertainty

Embedded single-step tasks test simulated temperature, humidity, and light calls across three rooms, plus unsupported requests requiring refusal. Raw responses are saved before strict JSON parsing. Malformed, empty, truncated, or timed-out outputs fail, with unsupported calls reported separately. General tool calling uses a fixed Berkeley Function Calling Leaderboard v3 sample excluded from calibration and selection [11]. Multistep and recovery tests come later. Paired 95% intervals quantify loss using exact bounds for independent cases and group-weighted bounds for related variants.

## 5. Outcomes and Limitations

Measure correct tool calls on supported requests, tokens per success including failed attempts, next-token loss and perplexity under a shared tokenizer, and time per request. Record model bytes and peak resident memory [12]. The prototype target is 80%, with later goals of 90% and 95%. Limits include simulated devices, one board, a narrow domain, possible benchmark overlap, and single-seed laptop runs.

## 6. Results

No formal results exist yet. Populate Table 1 and Figures 1 and 2 after testing.

[RESULTS_TABLE]

Table 1. Embedded task results on the UNO Q. Loss is relative to the 16-bit model and includes a paired 95% interval. Report tokens per success and file size alongside the table.

Figure 1. Placeholder for single-step accuracy versus model file size, separating qualifying and non-qualifying runs.

Figure 2. Placeholder for peak resident memory versus median latency among qualifying variants, marking the tradeoff frontier.

## 7. Discussion

Once measured, assess whether baseline accuracy allowed a fair compression test. Note which errors rose after quantization, including wrong rooms, bad arguments, or unintended calls. Judge whether calibration outperformed standard 4-bit beyond uncertainty. Keep general tool-use changes separate from embedded tasks, and weigh memory headroom and latency limits.

## 8. Conclusion

[Pending measurement. Report which questions were supported, rejected, or inconclusive after runs and audits finish.]

## 9. Reproducibility

Each run logs a unique ID, code revision, SHA-256 digests, seeds, build flags, hardware, raw outputs, failures, and rerun commands. Large weights stay outside version control. Figures regenerate from saved JSON without retraining. A Lean 4.19.0 proof checks ideal half-step integer rounding with C++17 boundary tests, without claiming network accuracy.

## 10. AI assistance disclosure

Codex and Gemini assisted with planning, code, tests, literature screening, and manuscript preparation. [Describe the author’s checks on the references, code, measurements, and conclusions before submission.]

## 11. References

[1] Arai and Ichikawa. “Quantization Error Propagation: Revisiting Layer-Wise Post-Training Quantization.” arXiv:2504.09629v3 (2026). https://arxiv.org/abs/2504.09629v3

[2] Lee et al. “LittleBit: Ultra Low-Bit Quantization via Latent Factorization.” arXiv:2506.13771v5 (2026). https://arxiv.org/abs/2506.13771v5

[3] Ladhak et al. “One Model to Loop Them All: Elastic Latent Recurrence for Language Models.” arXiv:2610.12582v1 (2026). https://arxiv.org/abs/2610.12582v1

[4] Sowti Khiabani et al. “Optimizing Small Language Models for In-Vehicle Function-Calling.” arXiv:2501.02342v1 (2025). https://arxiv.org/abs/2501.02342v1

[5] Frantar et al. “GPTQ: Accurate Post-Training Quantization for Generative Pre-Trained Transformers.” ICLR 2023, arXiv:2210.17323v2 (2023). https://arxiv.org/abs/2210.17323v2

[6] Lin et al. “AWQ: Activation-Aware Weight Quantization for On-Device LLM Compression and Acceleration.” MLSys 2024, arXiv:2306.00978v6 (2024). https://arxiv.org/abs/2306.00978v6

[7] Eldan and Li. “TinyStories: How Small Can Language Models Be and Still Speak Coherent English?” arXiv:2305.07759v2 (2023). https://arxiv.org/abs/2305.07759v2

[8] Hugging Face. “SmolLM2-135M-Instruct.” https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct

[9] Arduino. “Arduino UNO Q Documentation.” https://docs.arduino.cc/hardware/uno-q/

[10] ggml-org. “llama.cpp Importance Matrix.” https://github.com/ggml-org/llama.cpp/blob/master/tools/imatrix/README.md

[11] Gorilla LLM. “Berkeley Function Calling Leaderboard.” https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard

[12] Linux man-pages. “getrusage(2).” https://man7.org/linux/man-pages/man2/getrusage.2.html
