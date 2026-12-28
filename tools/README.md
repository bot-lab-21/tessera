# tools

Build tools that run as part of CI or pre-commit hooks.

<!-- crate table -->
<table>
<tr><th>Folder</th><th>Crate</th><th>Description</th></tr>
<tr><td><a href="calibrate">calibrate/</a></td><td>tessera-calibrate</td><td>Times kernels on this machine and stores what they cost</td></tr>
<tr><td><a href="hessians">hessians/</a></td><td>tessera-hessians</td><td>Layer-streaming BF16 Hessian calibration generator for exlr8</td></tr>
<tr><td><a href="inspect">inspect/</a></td><td>tessera-inspect</td><td>Draws a model's graph, its lowering per rank, and tokens between ranks</td></tr>
<tr><td><a href="ling32_moonshots">ling32_moonshots/</a></td><td>tessera-ling32-moonshots</td><td>Exact Ling-3.2-Flash moonshot prototypes and randomized verification harnesses</td></tr>
<tr><td><a href="load">load/</a></td><td>tessera-load</td><td>Drives concurrent requests against tessera-serve and reports throughput</td></tr>
<tr><td><a href="parity">parity/</a></td><td>tessera-parity</td><td>Every model against its reference, the interpreter and the device</td></tr>
<tr><td colspan="3"><a href="parity"><b>parity/</b></a></td></tr>
<tr><td>&emsp;<a href="parity/cases">cases/</a></td><td>tessera-parity-cases</td><td>Engine and lowering cases that run across models</td></tr>
<tr><td><a href="publish">publish/</a></td><td>tessera-publish</td><td>Merges the workspace crates into the crates that go to crates.io</td></tr>
<tr><td><a href="ranks">ranks/</a></td><td>tessera-ranks</td><td>Runs one rank of a sharded Qwen3 forward pass, joined over TCP</td></tr>
<tr><td><a href="references">references/</a></td><td>tessera-references</td><td>Fetches the reference files the parity tests read</td></tr>
<tr><td><a href="rowpack">rowpack/</a></td><td>tessera-rowpack</td><td>Builds exlr8 row-form expert layers from cook files</td></tr>
<tr><td><a href="weightmap">weightmap/</a></td><td>tessera-weightmap</td><td>Measures weight name rules over a header-only checkpoint corpus</td></tr>
</table>
