# AscendStore / GDN 性能改动报告

三个已完成的性能改动，以及它们的实测收益和复现方法。

- 基线：`vllm-project/vllm-ascend` 的 `main` @ `853b568`（2026-12-23），对应 vllm v0.35.0 开发版。
- 每个特性分支只有一个基于该基线的提交，可以独立合入。
- 提交署名为 `FZ <2865713811@qq.com>`，带 DCO 签名。

## 分支

| 分支 | 内容 | 提交 |
|---|---|---|
| `0.35_ascend_store_wire_metadata` | 调度器到 worker 的连接器元数据改为增量传输 | `77ff0a4` |
| `0.35_gdn_mixed_batch_slice` | GDN 混合批里连续排列的行用切片代替 Gather | `346f938` |
| `0.35_ascend_store_interval_lookup` | AscendStore 查找按递增的 token 区间查询，键的秩前缀只算一次 | `8e9865b` |
| `0.35_perf_reports` | 本报告和复现脚本 | — |

这些分支在推送前的本地名称依次是 `local/ascend-store-wire-metadata`、`local/gdn-mixed-batch-slice`、
`local/ascend-store-interval-lookup`。

## 收益情况

三个改动都只有局部指标的实测数据，没有统计上可靠的端到端收益。

### 元数据增量传输（`0.35_ascend_store_wire_metadata`）

调度器每步只发送相对上一步新增的块哈希和块表增量，worker 端还原成完整对象。

CPU 基准的结果（`ascend_store_wire_metadata/results/bench_output.txt`）：

| 场景 | 每步数据量（稳定后） | 调度器编码耗时（稳定后） |
|---|---|---|
| 16 个请求，上下文 131,072 token，1 个缓存组 | 5,240.5 KB → 6.63 KB | 35.69 ms → 4.49 ms |
| 8 个请求，上下文 131,072 token，1 个缓存组 | 2,612.5 KB → 4.04 KB | 11.06 ms → 2.41 ms |
| 8 个请求，上下文 140,000 token，5 个缓存组 | 11,506.7 KB → 5.99 KB | 89.91 ms → 9.14 ms |
| 同上，带已退出的滑动窗口页 | 11,048.2 KB → 6.03 KB | 89.15 ms → 14.05 ms |

- 第一个保存步骤仍是全量传输，上表是之后步骤的数字。
- 这是没有真实 KV 池的 CPU 基准，只说明调度器侧的序列化开销变小了。
- worker 端反序列化和重建对象的耗时没有下降，例如第一种场景是 6.28 ms。
- 端到端的首 token 延迟和吞吐没有测过。

### GDN 混合批切片（`0.35_gdn_mixed_batch_slice`）

投机解码行在混合批里连续排列时，不再对它们做 Gather，输出直接按切片写回。

A2 实卡对比（q38，Qwen4-35B-A3B BF16，TP2 + 专家并行 + MTP 3 个草稿 token，8 个并发请求）：

| | 基线 | 修改后 |
|---|---|---|
| 输出吞吐（3 轮） | 205.0 / 208.7 / 209.3 tok/s | 210.1 / 210.9 / 214.6 tok/s |
| 每轮耗时（3 轮） | 7.34 / 7.21 / 7.19 s | 7.16 / 7.13 / 7.01 s |
| 算术题正确数 | 55 / 64 | 56 / 64 |
| MTP 平均接受长度 | 2.6–2.8 | 2.6–2.8 |

- 输出吞吐平均高 2.0%，但每边只有 3 轮，差距接近轮次之间的波动，不能当作确定的收益。
- 原始结果在 `gdn_mixed_batch_slice/results/` 下。

A3 实卡对比（单卡，Qwen3.5-4B BF16 + MTP 2 个草稿 token，64 道并发算术题）：

| | 基线（2 轮） | 修改后（2 轮） |
|---|---|---|
| 正确数 | 64 / 64，64 / 64 | 64 / 64，64 / 64 |
| 耗时 | 87.2 s，87.0 s | 87.1 s，87.0 s |
| MTP 平均接受长度 | 2.35，2.35 | 2.37，2.61 |

- A3 上两边耗时相同，没有测出收益。
- A3 机器是 CANN 9.1，装不了基线要求的 torch 2.13，所以把改动移植到 vllm-ascend 0.30.0.post2 上验证，移植脚本见下文。这轮验证只说明切片路径在 A3 上结果正确。
- 测试里混合批只有 3 行投机解码 token，省掉的 Gather 本身很小。收益应随同时解码的请求数增大，这一点没有测。
- TileLang 原位验证这条路径只对 A5 开启，没有在实卡上跑过，只有 CPU 测试。

### AscendStore 查找区间分块（`0.35_ascend_store_interval_lookup`）

查找不再一次查完整条提示词，而是从 4,096 token 的区间开始，每查满一段就把下一段宽度加倍。每查完一段，用协调器的同一套判定算两次命中：一次只认已查到的块，一次把未查到的块当作存在；两次结果一致就停止。停止条件不依赖命中规则的具体实现，所以结果与全量查询相同，对按“最后一个可用位置”判定的循环状态组也成立。

15 万 token 提示词的基准（TP=2，16 token 的哈希块；存储用内存键集合模拟，每次调用 1 ms 加每键 1.2 µs）：

| 远端命中 | 全量查询 | 区间查询 |
|---|---|---|
| 无 | 18,750 键 / 1 次调用 / 53.2 ms | 512 键 / 1 次调用 / 26.4 ms |
| 前 20% | 18,750 键 / 1 次调用 / 54.4 ms | 7,680 键 / 4 次调用 / 41.2 ms |
| 整条 | 18,750 键 / 1 次调用 / 56.1 ms | 18,750 键 / 6 次调用 / 62.9 ms |

- 无命中和部分命中时查询的键数明显减少。
- 整条命中的提示词会变慢：调用从 1 次变成 6 次。这是这个改动的代价。
- 耗时来自模拟的存储延迟。真实收益取决于存储对每次调用和每个键各收多少开销，需要用真实存储再测。
- 区间大小用 `lookup_interval_tokens` 配置，默认 4096，设为 0 关闭。

## 复现

除实卡对比外，下面的命令都在 q38 的开发容器 `wzy85_asmeta_dev` 里跑过，该容器没有挂载 NPU。

### 元数据增量传输基准

```bash
git checkout 0.35_ascend_store_wire_metadata
git checkout 0.35_perf_reports -- perf_reports
cd perf_reports/ascend_store_wire_metadata
cp bench_wire_metadata.py ../../../tests/ut/distributed/ascend_store/
cd ../../..
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest \
    tests/ut/distributed/ascend_store/bench_wire_metadata.py -q -s
```

输出应与 `perf_reports/ascend_store_wire_metadata/results/bench_output.txt` 一致。

### 查找区间分块基准

```bash
git checkout 0.35_ascend_store_interval_lookup
git checkout 0.35_perf_reports -- perf_reports
cp perf_reports/ascend_store_interval_lookup/bench_interval_lookup.py \
    tests/ut/distributed/ascend_store/
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest \
    tests/ut/distributed/ascend_store/bench_interval_lookup.py -q -s
```

输出应与 `perf_reports/ascend_store_interval_lookup/results/bench_output.txt` 一致。

单元测试：`tests/ut/distributed/ascend_store/` 下共 2132 个通过、12 个跳过。

### GDN 混合批切片的实卡对比

脚本在 `perf_reports/gdn_mixed_batch_slice/` 下：

- `serve_ab.sh`：启动服务，通过环境变量 `CARDS` 指定卡号、`PORT` 指定端口。它沿用 `/data01/models/start_qwen4_tp2_c45.sh` 的参数。
- `ab_client.py`：混合的预填充和解码负载，输出吞吐和延迟。
- `ab_math.py`：并发算术题，输出正确数。
- `ab_compare.py`：对比两次 `ab_client.py` 的结果。

步骤：

1. 从 `quay.io/ascend/vllm-ascend:nightly-main` 启动两个容器，分别使用两组卡，启动参数带 `--privileged --shm-size=16g --network host` 并挂载 Ascend 设备。
2. 把分支里的 `vllm_ascend/attention/gdn.py` 和 `gdn_attn_builder.py` 改动到镜像对应的提交上，以只读方式挂载到其中一个容器的同名路径，覆盖镜像里的文件。另一个容器保持原样作为基线。
3. 在两个容器里分别执行 `CARDS=<卡号> PORT=<端口> bash serve_ab.sh`。
4. 对两个端口各执行一次 `python3 ab_client.py <端口> 3 8 <间隔秒数> <输出.json>` 和 `python3 ab_math.py <端口> <输出.json> 64 8`。
5. 执行 `python3 ab_compare.py <基线.json> <修改后.json>`。

A3 上的验证使用 `a3_math.py` 和 `port_to_release_a3.py`：

1. 按 vllm v0.30.0 和 vllm-ascend v0.30.0.post2 的源码安装，安装 vllm-ascend 时设置 `SOC_VERSION=ascend910_9391 COMPILE_CUSTOM_KERNELS=1`，再安装 flash-linear-attention-npu-a3。
2. 执行 `python3 port_to_release_a3.py`，把切片改动打到安装的源码上。脚本按绝对路径 `/root/va/vllm-ascend-src` 找源码目录，需要先改成本机的路径。
3. 用 `--speculative-config '{"method":"mtp","num_speculative_tokens":2}'` 启动服务，执行 `python3 a3_math.py <端口> <输出.json> 64 8 0.3`。
4. 换回原始的 `gdn.py` 和 `gdn_attn_builder.py`，重复上一步作为基线。

## 没有完成的部分

| 项 | 状态 | 原因 |
|---|---|---|
| Owner-Push RDMA | 没有实现 | 需要新增跨实例的传输协议，只能在多机 RDMA 的 P/D 部署上验证 |
| A5 MXFP4 草稿头量化和 DFlash2 量化头 TopK | 没有实现 | 是 A5 内核级的工作，没有 A5 卡 |
| Bucket Co-Pooling | 没有实现 | 没有找到设计说明 |
| 共享前缀边界注入 | 没有实现 | 等上游 vllm#75424 合并 |
