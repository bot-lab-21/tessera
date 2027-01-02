# engine/rules

<!-- crate table -->
<table>
<tr><th>Folder</th><th>Crate</th><th>Description</th></tr>
<tr><td><a href="attention">attention/</a></td><td>tessera-attention</td><td>Attention kernels for the CPU and the GPU, registered as lowering rules</td></tr>
<tr><td><a href="ax8860-attention">ax8860-attention/</a></td><td>tessera-ax8860-attention</td><td>AX8860P rules for kept rows, rotary positions and attention</td></tr>
<tr><td><a href="ax8860-axk">ax8860-axk/</a></td><td>tessera-ax8860-axk</td><td>Builds AX8860P kernels from .axk files for lowering rules</td></tr>
<tr><td><a href="ax8860-delta">ax8860-delta/</a></td><td>tessera-ax8860-delta</td><td>AX8860P rules for causal depthwise conv and gated delta</td></tr>
<tr><td><a href="ax8860-experts">ax8860-experts/</a></td><td>tessera-ax8860-experts</td><td>AX8860P lowering rules for routed experts</td></tr>
<tr><td><a href="ax8860-linear">ax8860-linear/</a></td><td>tessera-ax8860-linear</td><td>AX8860P Neutron v7 linear matmul lowering rules</td></tr>
<tr><td><a href="ax8860-rows">ax8860-rows/</a></td><td>tessera-ax8860-rows</td><td>AX8860P row norm, elementwise, gather and argmax rules</td></tr>
<tr><td><a href="cases">cases/</a></td><td>tessera-rule-cases</td><td>Runs JSON lowering cases: pick checks and GPU parity</td></tr>
<tr><td><a href="composites">composites/</a></td><td>tessera-composites</td><td>Named composites: the ports and values a rule reads, checked against traces</td></tr>
<tr><td><a href="cpu">cpu/</a></td><td>tessera-cpu</td><td>CPU kernels for matmuls: short bodies over a dot primitive</td></tr>
<tr><td><a href="cuda-attention">cuda-attention/</a></td><td>tessera-cuda-attention</td><td>CUDA MLA, GQA, and indexer kernels, registered as lowering rules</td></tr>
<tr><td><a href="cuda-conv">cuda-conv/</a></td><td>tessera-cuda-conv</td><td>CUDA ragged causal conv kernels, registered as lowering rules</td></tr>
<tr><td><a href="cuda-delta">cuda-delta/</a></td><td>tessera-cuda-delta</td><td>CUDA Gated DeltaNet and Mamba-2 SSM kernels, registered as lowering rules</td></tr>
<tr><td><a href="cuda-delta-hh">cuda-delta-hh/</a></td><td>tessera-cuda-delta-hh</td><td>CUDA and ROCm multi-Householder delta kernels, registered as lowering rules</td></tr>
<tr><td><a href="cuda-dflash">cuda-dflash/</a></td><td>tessera-cuda-dflash</td><td>CUDA fused DFlash bridge, refine, and selector kernels</td></tr>
<tr><td><a href="cuda-ds41">cuda-ds41/</a></td><td>tessera-cuda-ds41</td><td>CUDA Blackwell rules for DeepSeek-V4.1 sparse attention and pooling</td></tr>
<tr><td><a href="cuda-ds41-index">cuda-ds41-index/</a></td><td>tessera-cuda-ds41-index</td><td>CUDA Blackwell rule for DeepSeek-V4.1 sparse indexing</td></tr>
<tr><td><a href="cuda-ds41-route">cuda-ds41-route/</a></td><td>tessera-cuda-ds41-route</td><td>CUDA Blackwell rules for DeepSeek-V4.1 routing, engram and RoPE tails</td></tr>
<tr><td><a href="cuda-fitq">cuda-fitq/</a></td><td>tessera-cuda-fitq</td><td>CUDA FITQ 1.0 dense and MoE kernels and lowering rules</td></tr>
<tr><td><a href="cuda-gqa256">cuda-gqa256/</a></td><td>tessera-cuda-gqa256</td><td>CUDA GQA-256, D=512 GQA and shared ReLU^2 kernels</td></tr>
<tr><td><a href="cuda-head">cuda-head/</a></td><td>tessera-cuda-head</td><td>CUDA screened LM head: INT4 screen, exact BF16 pick</td></tr>
<tr><td><a href="cuda-indexer">cuda-indexer/</a></td><td>tessera-cuda-indexer</td><td>CUDA group-indexer and tree-indexer kernels, registered as lowering rules</td></tr>
<tr><td><a href="cuda-int8">cuda-int8/</a></td><td>tessera-cuda-int8</td><td>CUDA int8/fp8 group and batched matmul and EP balance</td></tr>
<tr><td><a href="cuda-kernels">cuda-kernels/</a></td><td>tessera-cuda-kernels</td><td>CUDA kernel files and their lowering rules</td></tr>
<tr><td><a href="cuda-linear">cuda-linear/</a></td><td>tessera-cuda-linear</td><td>CUDA MXFP8 and linear lowering rules and kernels</td></tr>
<tr><td><a href="cuda-matmul">cuda-matmul/</a></td><td>tessera-cuda-matmul</td><td>CUDA NVFP4, MXINT8 SoA, BF16 N=256 and ReLU^2 GEMV kernels</td></tr>
<tr><td><a href="cuda-mhc">cuda-mhc/</a></td><td>tessera-cuda-mhc</td><td>CUDA 4-stream mHC kernels, registered as lowering rules</td></tr>
<tr><td><a href="cuda-mx4">cuda-mx4/</a></td><td>tessera-cuda-mx4</td><td>CUDA grouped MXFP4 MoE kernels, registered as lowering rules</td></tr>
<tr><td><a href="cuda-relu2">cuda-relu2/</a></td><td>tessera-cuda-relu2</td><td>CUDA MoE kernels: picked MXFP4</td></tr>
<tr><td><a href="cuda-rocm-attention">cuda-rocm-attention/</a></td><td>tessera-cuda-rocm-attention</td><td>CUDA and ROCm attention kernels, registered as lowering rules</td></tr>
<tr><td><a href="cuda-rocm-bf16">cuda-rocm-bf16/</a></td><td>tessera-cuda-rocm-bf16</td><td>CUDA and ROCm BF16 decode projections and stacked matmul rules</td></tr>
<tr><td><a href="cuda-rocm-qsa">cuda-rocm-qsa/</a></td><td>tessera-cuda-rocm-qsa</td><td>CUDA and ROCm QSA, Lightning Indexer and Gated DeltaNet lowering rules</td></tr>
<tr><td><a href="cuda-rocm-trellis">cuda-rocm-trellis/</a></td><td>tessera-cuda-rocm-trellis</td><td>CUDA and ROCm trellis matmul kernels, registered as lowering rules</td></tr>
<tr><td><a href="cuda-smlp">cuda-smlp/</a></td><td>tessera-cuda-smlp</td><td>CUDA SharedMlp kernel file and its lowering rules</td></tr>
<tr><td><a href="cuda-stacked-trellis">cuda-stacked-trellis/</a></td><td>tessera-cuda-stacked-trellis</td><td>CUDA stacked trellis matmul rules</td></tr>
<tr><td><a href="cuda-trellis-a8">cuda-trellis-a8/</a></td><td>tessera-cuda-trellis-a8</td><td>CUDA int8 activation path for rotated pmul1x-f16 trellis prefill</td></tr>
<tr><td><a href="cuda-trellis-moe">cuda-trellis-moe/</a></td><td>tessera-cuda-trellis-moe</td><td>CUDA fused trellis MoE decode and prefill kernels, registered as lowering rules</td></tr>
<tr><td><a href="cuda-trellis-relu2">cuda-trellis-relu2/</a></td><td>tessera-cuda-trellis-relu2</td><td>CUDA MoE kernels: fused ReLU^2 trellis</td></tr>
<tr><td><a href="device">device/</a></td><td>tessera-device</td><td>Device headers and import scanner for recipe kernels</td></tr>
<tr><td><a href="device-grid">device-grid/</a></td><td>tessera-device-grid</td><td>Persistent-grid collectives and the resident whole-step decoder</td></tr>
<tr><td><a href="device-linear">device-linear/</a></td><td>tessera-device-linear</td><td>CUDA and ROCm dense and GEMV matmul rules</td></tr>
<tr><td><a href="fused">fused/</a></td><td>tessera-fused</td><td>DSL fused row kernels</td></tr>
<tr><td><a href="guest">guest/</a></td><td>tessera-guest</td><td>The recipe module ABI: memory hand-off and the table format</td></tr>
<tr><td><a href="hca">hca/</a></td><td>tessera-hca</td><td>Hierarchical compressed attention kernels registered as lowering rules</td></tr>
<tr><td><a href="intel-attention">intel-attention/</a></td><td>tessera-intel-attention</td><td>Intel Xe2 OpenCL C attention lowering rules</td></tr>
<tr><td><a href="intel-linear">intel-linear/</a></td><td>tessera-intel-linear</td><td>Intel Xe2 OpenCL C linear matmul and GEMV lowering rules</td></tr>
<tr><td><a href="intel-relu2">intel-relu2/</a></td><td>tessera-intel-relu2</td><td>Intel Xe2 rules for picked MXFP4 experts</td></tr>
<tr><td><a href="intel-trellis">intel-trellis/</a></td><td>tessera-intel-trellis</td><td>Intel Xe2 EXLR8 trellis decode rules</td></tr>
<tr><td><a href="kernels">kernels/</a></td><td>tessera-kernels</td><td>Kernels and the lowering rules for each</td></tr>
<tr><td><a href="linear">linear/</a></td><td>tessera-linear</td><td>Generated matmul kernels, registered as lowering rules</td></tr>
<tr><td><a href="metal-attention">metal-attention/</a></td><td>tessera-metal-attention</td><td>Metal attention and indexer kernels, registered as lowering rules</td></tr>
<tr><td><a href="metal-attention-tx">metal-attention-tx/</a></td><td>tessera-metal-attention-tx</td><td>Metal 4 tensor-op kernels for attention and group indexing</td></tr>
<tr><td><a href="metal-delta">metal-delta/</a></td><td>tessera-metal-delta</td><td>Metal Gated DeltaNet, KDA and causal conv kernels, registered as lowering rules</td></tr>
<tr><td><a href="metal-ds41">metal-ds41/</a></td><td>tessera-metal-ds41</td><td>Metal rules for DeepSeek-V4.1 attention, sparse indexing and routing</td></tr>
<tr><td><a href="metal-flash">metal-flash/</a></td><td>tessera-metal-flash</td><td>Metal flash attention kernels, registered as lowering rules</td></tr>
<tr><td><a href="metal-kernels">metal-kernels/</a></td><td>tessera-metal-kernels</td><td>Metal argmax, batched matmul, convolution and rope kernels, registered as lowering rules</td></tr>
<tr><td><a href="metal-linear">metal-linear/</a></td><td>tessera-metal-linear</td><td>Metal matmul, stacked and MoE kernels, registered as lowering rules</td></tr>
<tr><td><a href="metal-linear-tx">metal-linear-tx/</a></td><td>tessera-metal-linear-tx</td><td>Metal 4 tensor-op stacked and linear lowering rules</td></tr>
<tr><td><a href="metal-mhc">metal-mhc/</a></td><td>tessera-metal-mhc</td><td>Metal HyperConn, mHC, norm-gate and wide-residual kernels, registered as lowering rules</td></tr>
<tr><td><a href="metal-trellis">metal-trellis/</a></td><td>tessera-metal-trellis</td><td>Metal dense and picked trellis matmuls, registered as lowering rules</td></tr>
<tr><td><a href="metal-trellis-a8">metal-trellis-a8/</a></td><td>tessera-metal-trellis-a8</td><td>Metal int8 activation prefill for rotated pmul1x-f16 trellis on tensor ops</td></tr>
<tr><td><a href="metal-trellis-pg">metal-trellis-pg/</a></td><td>tessera-metal-trellis-pg</td><td>Metal 4 picked-group trellis tensor-op and split-NR lowering rules</td></tr>
<tr><td><a href="npu-hyper">npu-hyper/</a></td><td>tessera-npu-hyper</td><td>NPU rules for hyper-connections with any number of streams</td></tr>
<tr><td><a href="p2p-ce">p2p-ce/</a></td><td>tessera-p2p-ce</td><td>Copy-Engine DMA collectives, pluggable wire codecs and grid sums</td></tr>
<tr><td><a href="resident">resident/</a></td><td>tessera-resident</td><td>Runs one persistent kernel per rank, with its host proxy</td></tr>
<tr><td><a href="rocm-dflash">rocm-dflash/</a></td><td>tessera-rocm-dflash</td><td>ROCm fused DFlash bridge and refine kernels</td></tr>
<tr><td><a href="rocm-kernels">rocm-kernels/</a></td><td>tessera-rocm-kernels</td><td>ROCm kernel files and their lowering rules</td></tr>
<tr><td><a href="rocm-linear">rocm-linear/</a></td><td>tessera-rocm-linear</td><td>ROCm linear matmul, trellis MMA, and MoE lowering rules</td></tr>
<tr><td><a href="rows">rows/</a></td><td>tessera-rows</td><td>Portable row norm, softmax, sum, mean and L2 clip rules</td></tr>
<tr><td><a href="rules">rules/</a></td><td>tessera-rules</td><td>Links every lowering rule crate</td></tr>
<tr><td><a href="sites">sites/</a></td><td>tessera-sites</td><td>Patterns that lowering rules match at tree nodes</td></tr>
<tr><td><a href="tree-attn">tree-attn/</a></td><td>tessera-tree-attn</td><td>Exact tree-topology MLA/GQA/DSA attention, tree-causal masking, and accepted-path KV compaction rules</td></tr>
<tr><td><a href="tree-kda">tree-kda/</a></td><td>tessera-tree-kda</td><td>CPU and CUDA tree-topology KDA and conv verification kernels</td></tr>
<tr><td><a href="views">views/</a></td><td>tessera-views</td><td>Portable view, gather, cast, mask and Hadamard rules</td></tr>
<tr><td><a href="wasm">wasm/</a></td><td>tessera-wasm</td><td>Lowering rules a sandboxed wasm module proposes, over JSON</td></tr>
</table>
