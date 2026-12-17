# Weekly Report
## Previous Problems and Ongoing Work 

Learn about the two quantitative models, GPTQ and QTIP, and understand related concepts such as error compensation and lattice coding.

## Plan For This Week  

Read the relevant references of AWQ and understand the concept of activation quantization.

## Accomplishments 

Read and understand the AWQ paper as well as the underlying mathematical formulas.

1. understand the relationship about KV cache and limited memory.(what AWQ does to solve it)

During the forward propagation calculation of the model, the output values of each layer, which are the ordinary activation values, are discarded once they are calculated. However, KV Cache retains the previously calculated results, which leads to the problem of memory limitation.

AWQ starts from the model weights, reducing them from 16 bits to 4 bits, thereby freeing up more space for storing data in the KV cache, enabling the model to handle longer articles.

2. two core mechanisms of AWQ: Activation-aware and Equivalent Scaling

Collect the activation value statistics through forward propagation and identify the 1% significant channels

To avoid the hardware-unfriendly issue of mixed precision, AWQ scales the weights of the significant channels by a factor of s, while reducing the corresponding activation values by the same factor of s. The corresponding mathematical derivation proves that this operation can reduce the relative quantization error of the significant weights to 1/s of the original.

3. Acceleration of the underlying system implementation:TinyChat

By utilizing Kernel Fusion and 4-bit Weight Packing for the SIMD instruction set, the theoretical 4-fold memory compression is transformed into an actual inference acceleration of more than 3 times.

## Ongoing Work  

Is it feasible to quantify the activation values?

Prepare to read relevant literature such as "SmoothQuant".

## Plan for Next Week 

Summarize the current mainstream methods for suppressing outlier activation values in the industry (such as channel smoothing in SmoothQuant and mixed precision decomposition in LLM.int8()), and compile a Brief Survey.