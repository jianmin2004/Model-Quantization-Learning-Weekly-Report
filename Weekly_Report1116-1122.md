# Weekly Report
## Previous Problems and Ongoing Work 

Having understood weight quantization, how does activation quantization work? What kind of change occurred in between? How does SmoothQuant, as a typical representative work, carry out its operations?

## Plan For This Week  

Read the relevant references of SmoothQuant and understand how does SmoothQuant address the issue of outliers in activation values.

## Accomplishments 

1. Why insist on doing W8A8? (What makes W8A8 more difficult than W4A16?)

- W4A16 only quantizes the weights and activations to FP16: It only saves memory, and the saved space can be reserved for KV Cache, but the matrix multiplication is still FP16, so no computing power is saved.
- W8A8 quantizes both the weights and activations into INT8: Only by doing this can it use the INT8 GEMM kernel, and at the same time save bandwidth and accelerate the calculation. This is the real bottleneck of large model services.
- The difficulty lies in: When the LLM exceeds ~6.7B parameters, systematic outliers appear in the activations, with an amplitude about 100 times that of normal activations. Direct quantization will completely ruin the activation accuracy (in OPT-175B, the naive W8A8 only has 35.5% ≈ random guessing).

2. What characteristics of outliers does the method rely on?

- Three characteristics:
 1. The activation ratio is difficult to quantify
 2. Outliers occupy a large range (Δ = max/127, being stretched by outliers, leaving only 2-3 valid quantization levels in the ordinary channels) 
 3. Outliers remain fixed on a few channels and do not change with tokens (persist in fixed channels).
- The most crucial point is the third one: Because outliers are stably "fixed" on a few input channels (in the Ci direction), a smooth factor s that is estimated offline for each channel can be used to suppress them. If outliers randomly drift in each sentence, there is no stable target to target, and s fails, and the method does not hold.

3. Why is Y = (X/s) * (sW) both "equivalent" and "reduces error"?

- There is no contradiction. These two things belong to different levels:
- Equivalence: Dividing by s and multiplying by s cancel each other out in the middle, and the output Y remains completely unchanged → the model is lossless and does not require training.
- Reducing error: Quantization error = Δ/2, Δ = max/127. After dividing the activation by s → the max value of the corresponding channel becomes smaller → Δ_X becomes smaller → the quantization steps become finer → the error becomes smaller. At the same time, sW makes the weight max larger and Δ_W larger, but the weight distribution is flat and has a large margin, which can withstand it.
- A causal chain in one sentence: s↑ → max of activation↓ → Δ_X↓ → error↓. Equivalence ensures "output remains unchanged", and the redistribution of Δ explains "error shifts from activation to weights".

4. The direction of α and the reason for choosing the middle value

- Formula: s_j = max(|X_j|)^α / max(|W_j|)^(1−α)
- Direction: 
- When α increases (s increases) → more difficulty is imposed on the weights; when α decreases (s decreases) → more difficulty is imposed on the activation.
- Why not choose the extremes: 
- α = 0 (s is small) → the activation is not flattened → activation quantization collapse; α = 1 (s is large) → the weights are magnified to outliers → weight quantization collapse.
- It must be the middle value: Only when α falls within the 0.4 - 0.6 sweet zone, is the maximum amplitude of activation and weights close, and the same INT8 quantizer is sufficient for both sides. Models with more outliers (GLM-130B) use α = 0.75, and LLaMA uses 0.8 - 0.9.
- Note: Choosing α = 0/1 does not degenerate into AWQ/GPTQ; it only smooths the imbalance of the proportion and causes collapse of quantization on one side.

5. Why can't per-channel activation quantization be implemented by hardware? And why can SmoothQuant achieve this?

- INT8 GEMM (Tensor Core) is a fixed high-throughput pipeline. per-channel scaling acts on the inner dimension Ci and needs to insert low-throughput instructions (conversion/CUDA Core operations) during accumulation, which will interrupt the GEMM pipeline and cause performance collapse. GEMM only allows scaling along the outer dimensions (tokens T, output channels Co).
- SmoothQuant can do: Its s is not done at runtime but integrated offline into the parameters of the previous layer (LayerNorm/previous linear layer), quantizing X to X̂ before. The runtime kernel sees only the normal per-tensor/per-token INT8 GEMM, which is no different from conventional quantization.
- Key point: per-channel is done in the inner layer of GEMM (unachievable) vs SmoothQuant is done offline before GEMM (achievable).

6. LLM.int8() also maintains accuracy, why is it still not a good solution?

- LLM.int8() relies on mixed precision (outliers remain FP16 + the rest INT8), with poor hardware efficiency, and measured to be slower than FP16: Table 11 shows that on OPT-30B, LLM.int8() takes 654.9ms vs FP16's 659.9ms (≈ no acceleration), and on OPT-13B, 237ms, even slower than FP16's 152ms. While SmoothQuant O3 only takes 112ms.
- Conclusion: "Maintaining accuracy"≠"useful". SmoothQuant wins by truly accelerating pure INT8 GEMM and saving memory, without the overhead of mixed precision.

7. Why does O3 (static) lose accuracy? When should it not be used?

- O3 = per-tensor static, Δ is calibrated offline using 512 Pile sentences. The offline-stored activation distribution is not equal to the actual sample distribution during inference. When encountering more outlier tokens, the welded Δ cannot cover → overflow/truncation → error increases.
- Empirical evidence: BLOOM O3 drops by 0.8%, GLM-130B drops by approximately 1%. The paper attributes this to the mismatch between the static statistics and the actual distribution.
- Scenarios where it is not advisable to use: Fluctuating activation distribution, severe long-tail outliers, large differences between task input and calibration set (out-of-domain input, extreme prompts) → Should revert to O2/O1 and use dynamic step size for calculation.

## Ongoing Work  

How is the current W4A4 work being carried out?

I'm going to search for a paper on the arxiv website to see how the author's thinking is presented.

## Plan for Next Week 

Read this paper: Saliency-Aware Low-Rank Error Reconstruction. To understand what the current W4A4 research is doing.