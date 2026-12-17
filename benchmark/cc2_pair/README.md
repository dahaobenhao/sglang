# DSV4.1 Flash CC2 双 token 配对通信

基线为 `xutizhou/sglang` 的 `deepseek-base-optimization`，提交 `f15a9c49e51a73b5494b7fbd6304bde824db1d08`。实现参考 `8457f1b` 交接补丁，保留本分支已有的本地投影、SWA 和末 token 收集。

## 无损低精度（Lossless Low Precision）

在 Prefill 进程启动前设置 `SGLANG_ENABLE_LOSSLESS_LOW_PRECISION`。设为 `1` 同时开启 CC1、配对 CC2 和 SWA，设为 `0` 同时关闭。Smoke 可设为 `verify`，开启三项并额外校验 CC1 和 SWA 缓存字节。配对 CC2 与 C2 shadow 互斥。

总开关优先。未设置时，沿用 `SGLANG_V41_CP_PACKED_C1`、`SGLANG_DSV41_PAIR_CP`、`SGLANG_V41_CP8_SWA` 三个独立开关，默认全部关闭。单项对比脚本请保持总开关未设置。

## CC2 适用条件

设置 `SGLANG_DSV41_PAIR_CP=1` 后，仅在 CUDA eager、CP8 interleave、普通 V4.1 extend 上启用。小于 4096 行、超过原分片容量、通信量没有下降、开启 C2 shadow 等情况沿用原路径。Decode 和 CUDA Graph 不改。

原路径在本地投影后 AllGather 每个 token 的 FP32 KV 和 gate。新路径保留原始 interleave 分片和 MoE 归约顺序。按请求内绝对位置配对，每对只将一行投影以 FP32 送给另一行所在卡。接收方在两卡之间轮换，在本地用原算子完成 FP32 softmax 加权和原有的 BF16 转换及 RMSNorm，再 AllGather 每对的 BF16 latent。各请求尾部的 ring 状态按原始 FP32 位模式随包传输。奇数位置开头的分块先从 ring 读取上一块的偶数行，全部读取结束后才覆盖状态。后续 Index K 和压缩 KV 的写入复用基线逻辑。

单请求 4096 tokens、零前缀、ring=2、D=512 时，每个 CC2 源层每卡的 AllGather 输入由 512 × 4096 字节变为 (256 + 4) × 1024 字节，含通信填充。每卡还需发送 256 × 4096 字节的 FP32 配对数据。按 AllGather 的每卡发送量为输入的 7 倍估算，合计从 14 MiB 降至约 2.78 MiB。实际耗时还包括配对交换、索引和打包。

## 数值可复现性

在 8 张 6000D 上，关闭 CC2 后两次运行同一个 4095 token 请求，原始 Humming 配置的第 0 层路由专家输出出现差异。该层 Attention、MoE 输入、专家 ID 和权重均逐字节一致。切换到 grouped 仍出现差异。

验证和性能测试的两组都使用以下设置，只有 CC2 传输开关不同。

- `SGLANG_HUMMING_MOE_BATCH_INVARIANT=1` 让 Humming 在规划 w13 和 w2 时关闭 Stream-K，固定 K 维分块。框架默认关闭该选项。
- `SGLANG_SM120_PIN_MXFP8_CUTLASS=1` 让显式指定的 FlashInfer CUTLASS 处理 MXFP8 投影，阻止 SM120 在该路径自动切换到 b12x。框架默认关闭该选项。
- `SGLANG_TOPK_V2_MODE=2` 让 TopK V2 在分数相同时优先保留较小的索引。内核保证选中集合可复现，但不保证输出排列。V4.1 的 FP32 ragged TopK 在这个模式下按位置升序排列，保留末尾的 -1 填充，再生成物理槽位。DeepGEMM 的全量 TopK decode 路径在执行 Attention 前按物理槽位排序。框架默认模式为 1。

两组结果只衡量同一配置下 CC2 的影响，不能推断相对原始非确定性配方的提速或逐位一致性。复现原始基线使用 `SGLANG_HUMMING_MOE_BATCH_INVARIANT=0 SGLANG_TOPK_V2_MODE=1 SGLANG_SM120_PIN_MXFP8_CUTLASS=0 bash benchmark/cc2_pair/run.sh verify`。

## 运行

在空闲的 8 卡 6000D 主机和完整源码根目录执行。默认使用 MaaS 原生依赖镜像，挂载当前 Python 源码和只读模型目录。可用 `MODEL` 和 `IMAGE` 覆盖路径及镜像。两组默认保持 SWA 传输开关关闭，设置 `SGLANG_V41_CP8_SWA=on` 可两组同时开启。

```bash
bash benchmark/cc2_pair/run.sh smoke
bash benchmark/cc2_pair/run.sh all
```

- `smoke` 检查 CP8 配置和八进程启动，在构造整模型之前停止。随后加载真实的 2、8、14 层部分权重，用合成激活和稠密临时缓存比较逐字节输出、ring、跨块配对、请求换序及尾段映射。参考 TopK 和 Attention 只覆盖组件逻辑。SM120 跳过 SM90/100 FlashMLA。
- `verify` 用原生 one_batch 加载一次整模型，每个用例先在开关关闭时运行两次，逐字节通过后再与开启组比较。逐字节比较有效分页 KV、scale、Index K、ring、生产 TopK、prefill logits 和 3 步 decode 的各层 TopK、logits 及 token ID。任一差异或未命中新路径都中止。
- `all` 先执行 verify，通过后启动两次独立的离线 Engine。每组用单请求 4K、8K、16K、32K 输入，生成 32 个 token，预热 2 次、记录 9 次。比较首 token 延迟、末 token 延迟、输入和解码吞吐，检查两组生成序列和全部源层的路径日志。耗时包含调度和分片建表。百分比为 (新值 / 基线值 − 1) × 100。该配置不含 AgentX、P/D 分离或 DSpark 投机解码。

每次运行写到独立的 `cc2-results.*` 目录。仅当整模型逐字节检查通过且两组输出一致，才生成有效的 `comparison.jsonl`。

## CC1、CC2 与 SWA 联合验证

本版的 `verify` 在同一份 f15a9c49 衍生源码、相同的确定性设置下，先做关闭三项的基线复跑，再设置 `SGLANG_ENABLE_LOSSLESS_LOW_PRECISION=1` 开启三项。额外抓取第 20 层实际写入的 CC1 KV、Index K 和缩放因子。32K 还要在 verify 模式比较 CC1 和 SWA 的原始缓存字节，并确认三个传输路径实际命中。小输入和不满足布局条件的请求沿用原路径。

此处的整模型逐字节验证隔离三项通信变化。AgentX 由独立的 MaaS 双机控制脚本调度，使用 c6659c3e 作为性能基线。该跨版本对比还包含其他 CP 及调度变更，不能单独归因于通信优化。此目录的 `all` 仅用于原始单机 CC2 实验。
