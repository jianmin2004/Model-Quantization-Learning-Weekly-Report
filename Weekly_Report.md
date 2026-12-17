# Weekly Report
## Previous Problems and Ongoing Work 

After reading the relevant papers on activation value quantization, what are the differences and commonalities in the activations among the three papers: AWQ, SmoothQuant, and SERQ? This week, I will conduct an analysis and comparison of these three quantitative papers.

## Plan For This Week  

Read the relevant references of SERQ and understand how does SERQ address the issue of outliers in activation values. Besides, I will also conduct a comparison of the three papers.

## Accomplishments 

## 1. What makes W8A8 more difficult than W4A16? Why is it necessary to choose W8A8?

W4A16 only saves memory, while the matrix multiplication still uses FP16, so the computing power is not saved. W8A8 can use INT8 GEMM, which saves bandwidth and accelerates the calculation. The difficulty lies in that the activations have systematic outliers. Direct quantization would ruin the activations (in the naive W8A8 of OPT-175B, it is only 35.5%, approximately equal to random guessing).

## 2. Why does the equivalent transformation of SmoothQuant both "preserve equivalence" and "reduce errors"? Isn't this contradictory?

There is no contradiction. It ensures that the output Y remains unchanged; reducing the error comes from the fact that the error is redistributed after scaling - the activation divided by s becomes smaller, Δ becomes smaller, the steps become finer, and the error becomes smaller. And with a large amount of weight surplus, it can accommodate it. One is about "stability", and the other is about "moving the error".

## 3. α ranges from 0 to 1. Is the difficulty measured by moving towards activation or towards weights? Why must it be taken at the midpoint?

The larger the α value, the larger the s value, and the greater the difficulty shifts towards the weight. The smaller the α value, the greater the difficulty shifts towards the activation. There is a pit at each end. When α = 0, activation collapses; when α = 1, the weight collapses. Only between 0.4 and 0.6, the max values are close, and a single quantizer is sufficient.

## 4. Per-channel activation quantization is mathematically effective, but why can't it be done on the GPU? And why can SERQ do it?

Per-channel operates on the inner dimension Ci and requires inserting low-throughput instructions during the GEMM accumulation process, which will interrupt the Tensor Core pipeline. The scaling of SERQ (and SmoothQuant) is not done at runtime but is offline soldered into the parameters of the previous layer. The quantization is completed before runtime, and what is seen at runtime is just an ordinary INT4 GEMM.

## 5. What is the fundamental difference between SERQ and L2QER?

L2QER combines L1 and L2 matrices in series, and requires online quantization once in the middle. SERQ uses only one R, directly calculating residuals for significant rows, performing a narrow matrix multiplication at once, with a full link of pure 4-bit, without online quantization, so it is faster.

## 6. Is the "significant" in SERQ the same as that in AWQ?

The basis for judgment is the same (both focus on activation), but the actions are different: AWQ is to scale the significant weights of protection, while SERQ is to perform low-rank reconstruction for significant rows. One is "protection", and the other is "directional repair".

## 7. How much can the static compensation of SERQ solve in the Agent scenario?

The internal distribution can solve 80% to 90% of the problems. However, the multi-step generation of the Agent is a long-tail issue, and it can only compensate for about half of it. The GSM8K 23 vs 48 example is evidence of this. The root cause is that s, P, and R are all static. R and P are the first to mismatch, and SERQ, in order to save latency, actively gave up the online mechanism.

## 8. Will the additional overhead of low-rank branching outweigh the advantages of W4A4?

Scenario breakdown. Prefill and large batch cannot be processed. TTFT is 2 times faster and saves 2.48 times of memory usage. The low-rank branch is diluted by the main path. However, when batch=1, a single decode will be consumed. TPOT is only 0.47 times faster than FP16, which is slower than FP16 because decoding is the bandwidth bottleneck. The memory advantage remains.

## 9. Since SERQ is not the one with the highest accuracy, why did we choose it?

FlatQuant has higher accuracy but requires floating-point affine transformation during training and operation. SERQ is training-free, has the shortest calibration time and the lowest latency overhead. Its positioning is the most cost-effective among training-free W4A4 solutions, and it exposes the limitations of "W4A4" the most clearly, which is exactly what we need to do next.

## 10. Why is it said that the static method in the Agent scenario is not good? Is there any data to support this claim?

There are two points. The first is that in SERQ's own Table 6, W4A4 GSM8K was cut in half and LongBench also significantly declined. These are the data from the paper itself. The second is that the robustness in Table 5 was only verified on WikiText/Pile, and did not cover the distribution of tool invocations.

## Plan for Next Week 

Read the motivation sections of these three documents to explore what the research motivations are. Utilize AI tools to understand the code sections of these three papers and clarify the entire quantitative pipeline. Further understand why a certain design is beneficial for the operation of the chip.