# hotbase —— 不停服务替换共享基座权重的加载运行时

几个小模型共用同一份基座权重、各自挂不同补丁（LoRA 式低秩增量）。本仓库实现了一个
**可在服务持续响应期间替换基座权重** 的加载运行时，并给出可复现的安全性验证与
内存策略对比：

- **版本钉死**：每个补丁的清单声明唯一兼容的基座版本（精确匹配 + 张量形状校验），
  不兼容的搭配在加载门禁被拒绝。
- **原子发布 + 先验后换**：权重/清单经临时文件 + `os.replace` 原子发布；任何代在
  进入服务前必须通过 `size → sha256 → 容器结构 → 兼容性` 四重校验。损坏的补丁、
  只写了一半的新基座、错版本/错形状补丁的并发加载全部失败，**旧代继续服务、零错误响应**。
- **RCU 句柄保活**：请求持有不可变 `GenerationSet`（基座代 + 补丁代 + 来源指纹），
  换基只翻转路由指针；在途请求的引用计数保证其使用的文件映射不被 unmap。
- **真实权重 + 真实推理**：用 numpy（Adam + 手工反向传播）训练了一个 3.62M 参数的
  字符级 MLP 语言模型作为基座（fp32 ≈ 14.5 MB），以及 4 个 rank=8 的 LoRA 补丁
  （每个 ≈ 218 KB，分别在诗歌/算术语料上训练）。运行时用 mmap + numpy 真实执行
  贪心解码。
- **逐条来源审计**：每条成功响应携带 `provenance`（基座/补丁的版本、sha256、bundle
  指纹）。审计器在**独立进程**中只凭磁盘文件重新校验哈希/兼容性并逐 token 复算推理，
  证明每条成功响应都来自一组完整且兼容的文件。
- **内存对比**：同一并发负载下，对比「保留两份映射（dual RCU）」与「分时接管
  （单映射槽 + 屏障换槽）」的峰值 RSS / 权重映射驻留与延迟代价。

## 目录结构

```
hotbase/
  format.py    HBW1 权重容器、清单、sha256、兼容性规则
  store.py     原子暂存/发布、四重校验、mmap 代、引用计数
  model.py     字符级 MLP 前向、分词、贪心解码、LoRA 应用
  train.py     numpy Adam 训练（基座 + LoRA，含反向传播）
  runtime.py   HotBaseRuntime（双映射 RCU）/ TimeshareRuntime（分时接管）
  audit.py     独立审计器（磁盘重校验 + token 复算，支持批量分组）
  memory.py    VmRSS / ru_maxrss / /proc/self/smaps 权重映射驻留测量
  faults.py    故障注入（损坏补丁 / 半截基座 / 错版本 / 错形状 / 缺清单）
  corpora.py   训练语料（通用句式、押韵诗、合成算术）
scripts/
  build_weights.py   训练并发布 data/store 下的真实权重
  run_demo.py        端到端演示：并发流量 + 并发故障 + 好基座 rollout + 审计
  verify_reports.py  独立进程复核 reports/responses.jsonl
  bench_memory.py    两种策略子进程对比，产出 reports/memory_compare.json
  ab_check.py        同一基座「裸权重 vs 挂补丁」A/B 推理对照
  run_all.sh         一键复现
tests/test_runtime.py  7 个离线单元测试（合成小权重，空闲机约 2–3s 跑完）
data/store/          生成的权重库（gitignore，可重建）
reports/              运行报告（JSON/JSONL）
```

## 快速开始

```bash
python3 -m venv .venv
.venv/bin/python -m pip install numpy          # 仅需 numpy（训练/推理/测量）

# 1) 训练真实权重（完整约 15–25 分钟；--quick 约 1–2 分钟冒烟）
.venv/bin/python -I scripts/build_weights.py

# 2) 单元测试
.venv/bin/python -I -m unittest discover -s tests -v

# 3) 端到端演示（约 15s，含审计）
.venv/bin/python -I scripts/run_demo.py

# 4) 独立进程复核全部响应
.venv/bin/python -I scripts/verify_reports.py

# 5) 内存策略对比（两个隔离子进程，约 2–4 分钟）
.venv/bin/python -I scripts/bench_memory.py

# 6) 可选：同一基座裸权重 vs 挂补丁的 A/B 对照
.venv/bin/python -I scripts/ab_check.py

# 也可一键：bash scripts/run_all.sh --quick
```

> 运行脚本会在 import numpy 前把 `OPENBLAS_NUM_THREADS` 等设为 1，使服务与审计
> 使用同一套单线程内核，贪心 `argmax` 结果逐位可复现（审计因此可以精确比对 token 序列）。

## 运行时语义

### 文件集与发布

一个可服务的完整文件集 `GenerationSet` = 一个已验证的 `BaseGeneration`
（`bases/base-<version>.wb` + `manifests/bases/base-<version>.json`）+
一个已验证的 `PatchGeneration`（`patches/<patch-id>.wp` +
`manifests/patches/<patch-id>.json`）。

- 权重容器 `HBW1`：`MAGIC + header_len + JSON header（张量名/dtype/shape/对齐偏移）
  + 对齐的 float32 数据区`；运行时直接 `mmap` 后用 `np.frombuffer` 建只读视图，
  推理不拷贝权重。
- 清单记录整个文件的 `sha256`、`size` 与张量规格；清单本身也是
  「临时文件 + fsync + `os.replace` + 目录 fsync」原子发布。
- 加载门禁（`format.verify_container_against_manifest` + `assert_compatible`）：
  文件存在且大小一致 → sha256 一致 → 容器 magic/header/张量名/形状/数据边界一致
  → 补丁 `declares_base == base.version` 且 LoRA A/B 形状与基座目标矩阵吻合。

### 策略 A：保留两份映射（`HotBaseRuntime`，产品默认）

```
旧路由 poetry/math ──► GenerationSet{ base-1.0.0 (mmap), patch-*-1 }  ◄── 在途请求 Handle 引用
新路由 poetry-v2/math-v2 ──► GenerationSet{ base-2.0.0 (mmap), patch-*-2 }
```

1. 新基座/新补丁在旧代继续服务时完成校验与 mmap；
2. 新路由注册是一次字典赋值（原子发布），客户端下一次请求即命中新代；
3. 旧路由注销后其 `GenerationSet.retire()`，在途 `Handle` 全部释放时逐层
   `release()`，引用计数归零且已退役的代才 `mmap.close()`（RCU + drain）；
4. 由于补丁按声明版本钉死，`poetry-1/math-1` 可以**继续跑在 base 1.0.0 上**，
   而 `poetry-2/math-2` 跑在 base 2.0.0 上——两份基座映射在过渡期并存是
   兼容性语义的直接结果；旧模型下线并回收后内存回落到一份。

### 策略 B：分时接管（`TimeshareRuntime`）

单映射槽位 + 条件变量屏障：

1. **先做无映射全量校验**（流式 sha256 + 头部 + 兼容性）；坏新包在进入屏障前
   被拒，旧 bundle 完全不动（故障注入的 3 类坏接管全部走这条路径）；
2. 置 `switching`，新请求在条件变量上排队（不报错）；
3. 等 `inflight == 0`（在途排空）；
4. `retire + close` 旧 bundle → 旧基座 mmap 解除；
5. mmap 新基座/补丁、发布新 bundle、清 `switching` 并 `notify_all`；
6. 排队请求在新槽位上继续。

峰值权重驻留约为一份基座，代价是接管关键区（排空 + unmap + map）内的请求排队，
表现为延迟尖峰（基准记录 p99/max 与 `takeover.barrier_ms`）。

## 故障与正确性验证

`scripts/run_demo.py` 启动 10 个客户端线程持续推理，在 ~2s 时用 `Barrier(6)`
**并发**发起 5 个坏加载 + 1 个好 rollout：

| 并发加载动作 | 注入方式 | 预期 | 实测错误类型 |
|---|---|---|---|
| 损坏补丁 `broken-1` | 复制 poetry-1 并翻转数据区 96 字节，清单保留原 sha | 拒绝 | `IntegrityError: sha256 校验失败` |
| 半截新基座 `base-2.1.0` | 只写模板文件 35% 即「崩溃」，清单声明完整 size | 拒绝 | `IntegrityError: 文件大小 … != 清单声明 …` |
| 未知声明基座 `wrongver-1` | 补丁声明 `9.9.9` | 拒绝 | `ManifestError: 基座 '9.9.9' 的清单不存在` |
| 形状篡改补丁 `shapebad-1` | 清单 LoRA rank 改成 16，文件张量仍是 rank 8 | 拒绝 | `CompatibilityError: A 形状 (8,768) 与 … rank=16 不符` |
| 缺清单基座 `base-3.0.0-draft` | 数据文件已拷贝、清单未发布 | 拒绝 | `ManifestError: 清单不存在` |
| 好 rollout | base 2.0.0 + poetry-2/math-2 | 成功并新增路由 | bundle 指纹入响应 |

演示结束后 `Auditor` 对 `responses.jsonl` 中**每一条**成功响应：重算 bundle 指纹、
比对响应中的 sha/版本字段、重新校验磁盘文件、用磁盘映射重新贪心解码并逐 token 比对。
`scripts/verify_reports.py` 再在**独立进程**里复核同一 JSONL。单元测试另覆盖
RCU 引用计数回收、分时接管旧映射确实关闭、审计能发现事后字节损坏等 7 个场景。

## 内存对比方法

`scripts/bench_memory.py` 以**独立子进程**分别运行 `dual` / `timeshare`
（`ru_maxrss` 因此是每个策略的干净峰值），两模式使用完全相同的负载脚本：
10 个客户端线程、相同提示词序列、阶段一打 v1 路由 3s、切基时刻并发故障加载 +
换基、阶段二打 v2 路由至 8s；每次响应记录外部墙钟延迟；后台采样线程每 4ms 读
`/proc/self/status:VmRSS`、每 20ms 解析 `/proc/self/smaps` 汇总
`data/store` 下 `.wb/.wp` 映射的精确 `Rss`，并在换基前后/回收后取事件快照。
结果写入 `reports/bench/{dual,timeshare}.json` 与 `reports/memory_compare.json`。

> 下面的数字全部来自 2026-12-02 在本机（Linux WSL2 x86_64 / Python 3.11.2 /
> numpy 2.4.6，仅依赖 numpy）对 `data/store` 全量真实权重的实际运行；
> 服务、审计、基准进程均固定单线程 BLAS，贪心解码逐位确定。
> 原始报告：`reports/demo_report.json`、`reports/audit_report.json`、
> `reports/memory_compare.json`、`reports/bench/{dual,timeshare}.json`、
> `reports/ab_check.json`、`reports/build_summary.json`。

## 运行结果（2026-12-02 实测）

### 1. 真实训练的权重（非随机桩）

字符级 MLP：`context=8, embed_dim=96, hidden=(1536,1536), vocab=48`，
基座 **3,620,400 个参数**（fp32 数据 14,481,600 B，加 HBW1 容器头与 64B 对齐后
文件 **14,482,632 B ≈ 13.81 MiB**）；LoRA rank=8 挂在全部 3 个 `layers.*.weight`
上，每个补丁 **55,680 个 A/B 参数**（222,720 B，容器文件 **223,406 B ≈ 0.21 MiB**）。
训练为 numpy Adam + 手写前向/反向传播（`scripts/build_weights.py`，日志
`reports/full_build.log`）：

| 产物 | 版本钉 | 训练（步数 / 耗时） | 训练质量（语料 CE） | sha256 前 16 位 |
|---|---|---|---|---|
| `base-1.0.0.wb` | — | 320 步 / 233.6 s | 通用句式语料末点 loss **0.085**（step 300） | `3ecd550b09df441d` |
| `base-2.0.0.wb` | — | 480 步 / 295.5 s | 扩展句式语料末点 loss **0.109**（step 450） | `4cdf276f8a848456` |
| `poetry-1.wp` | 只能配 `1.0.0` | 180 步 / 81.3 s | 诗歌语料 **8.11 → 0.24**（补丁后评估） | `2fab050cfee11f20` |
| `math-1.wp` | 只能配 `1.0.0` | 180 步 / 81.1 s | 算术语料 **15.67 → 1.16** | `9acc083a94f0f8af` |
| `poetry-2.wp` | 只能配 `2.0.0` | 180 步 / 89.6 s | 诗歌语料 **6.47 → 0.13** | `a515af8817ac3e5d` |
| `math-2.wp` | 只能配 `2.0.0` | 180 步 / 88.5 s | 算术语料 **17.77 → 1.15** | `177b29e4b724d241` |

基座 1.0.0 只在通用句式语料 `COMMON_V1` 上训练；诗歌/算术能力完全来自对应补丁
（见第 5 节 A/B 对照）。

### 2. 端到端演示：809 条成功响应、0 客户端错误、6 路并发加载全部符合预期

`scripts/run_demo.py`（10 个客户端线程持续推理 9 s，每请求 16 个新 token；
第 2.2 s 用 `Barrier(6)` **并发**发起 5 个坏加载 + 1 个好 rollout）：

- 流量结束：**成功响应 809 条，意外客户端错误 0 条**——故障并发窗口内旧服务全程可用；
- 运行内置分组审计：**809 / 809 通过**（4 个 bundle，磁盘重校验 + 逐 token 复算）；
- 之后 `scripts/verify_reports.py` 在**独立进程**复核同一 `reports/responses.jsonl`
  （`reports/audit_report.json`）：**809 / 809 `all_ok=true`，退出码 0**；
- 进程内存（采样器 + `ru_maxrss`）：峰值 VmRSS = ru_maxrss = **77.3 MB**；
  峰值权重映射驻留（smaps 汇总 `.wb/.wp` 的 `Rss`）= **28.48 MB**
  （base-1.0.0、base-2.0.0 各 14,144 kB 全驻留 + 4 个补丁各 220 kB）；
- 注销 v1 路由并 `retire_base("1.0.0")`、等在途句柄释放 0.5 s 后：权重映射驻留
  回落到 **14.67 MB**，smaps 中 `base-1.0.0.wb` 已消失（RCU 引用计数回收生效），
  仅剩 `base-2.0.0.wb` 与缓存中的补丁映射（每个仅 0.21 MB，保留供路由重注册）。

并发加载事件实测（`reports/demo_report.json`，墙钟含故障文件构造与 6 作业并发竞争；
纯门禁耗时见第 4 节基准子进程）：

| 并发作业 | 注入方式 | 预期/结果 | 事件墙钟 | 实测拒绝异常 |
|---|---|---|---:|---|
| 好 rollout | 注册 `poetry-v2←poetry-2`、`math-v2←math-2`（base 2.0.0） | ✅ 成功 | 255.1 ms | 两新路由上线，bundle 指纹 `62a06cc21a7a76322daa` / `5698982a3460cb6a28c4` |
| `corrupt-patch` | 复制 poetry-1 后翻转数据区 96 字节，清单保留原 sha | ❌ 拒绝 | 261.5 ms | `IntegrityError: …broken-1.wp: sha256 校验失败`（期望 `2fab050c…`） |
| `partial-base` | 只写 base-2.1.0 文件的 35%（5,068,921 B）即模拟崩溃，清单声明完整 size | ❌ 拒绝 | 1090.0 ms | `IntegrityError: 文件大小 5068921 != 清单声明 14482632` |
| `unknown-base-patch` | 补丁 `declares_base="9.9.9"` | ❌ 拒绝 | 589.7 ms | `ManifestError: 基座 '9.9.9' 的清单不存在` |
| `shape-mismatch-patch` | 清单 LoRA `rank` 篡改为 16，文件张量仍是 rank 8 | ❌ 拒绝 | 603.2 ms | `CompatibilityError: A 形状 (8, 768) 与目标 layers.0.weight (1536,768) + rank=16 不符` |
| `missing-manifest` | `base-3.0.0-draft.wb` 数据已拷贝、清单尚未发布 | ❌ 拒绝 | 418.4 ms | `ManifestError: …/manifests/bases/base-3.0.0-draft.json 不存在` |

`faults_rejected_as_expected=true`（恰好 5 个故障事件全部被拒）、
`good_rollout_succeeded=true`、演示进程退出码 0。

### 3. 逐条来源审计：任何成功响应都来自一组完整且兼容的文件

每条响应携带 `provenance`（base/patch 的 id、版本、文件、sha256、size 与
`bundle_fingerprint`）。审计器（`hotbase/audit.py`）对 JSONL 中每条记录：

1. 按 bundle 分组，**重新读取磁盘清单并对数据文件做全量 sha256**（不相信进程内状态）；
2. 重跑容器结构/张量形状/数据边界校验与补丁↔基座**精确版本钉** + LoRA 形状兼容；
3. 从磁盘重新 `mmap` 权重，用相同单线程内核**重新贪心解码**，要求 token 序列与
   响应中的 `token_ids` **逐 token 完全相等**。

本次正式运行：演示内置审计 809/809、独立进程 `verify_reports.py` 809/809；
内存对比两个基准子进程各自的审计为 **1054/1054** 与 **1039/1039**，全部 `all_ok`。
单元测试另覆盖「审计能发现响应之后的字节损坏」「RCU 句柄保活与回收」
「分时接管后旧映射确实关闭」「版本钉拒绝」等 7 个场景（本机空闲机
`Ran 7 tests … OK`，约 2.5 s）。

### 4. 内存对比：保留两份映射 vs 分时接管（同负载、隔离子进程）

`scripts/bench_memory.py` 以**两个全新子进程**分别运行 `dual` / `timeshare`
（`ru_maxrss` 因此是每个策略的干净进程峰值），负载完全相同：10 客户端线程、
相同提示序列、总时长 8 s、每请求 12 新 token；阶段一打 v1 路由 3 s，切基时刻
并发故障加载 + 换基，阶段二打 v2 路由。结果文件：
`reports/bench/dual.json`、`reports/bench/timeshare.json`、
`reports/memory_compare.json`。

| 指标（本次实测） | 策略 A：dual RCU 双映射 | 策略 B：timeshare 单槽+屏障 |
|---|---:|---:|
| **权重映射峰值驻留**（`/proc/self/smaps` 汇总 `.wb/.wp` 的 `Rss`） | **28.48 MB** | **14.24 MB** |
| 峰值时刻映射构成 | base-1.0.0 13.81 + base-2.0.0 13.81 + 4 补丁 ×0.21 | base-1.0.0 13.81 + 2 补丁 ×0.21（切换前） |
| 换基后快照映射 | overlap 28.48（两基座并存） | after-takeover **14.24**，smaps 仅剩 `base-2.0.0` + `poetry-2` + `math-2`（旧映射已 unmap） |
| 回收后权重驻留 | 14.67（注销 v1 路由 + retire base1 后） | —（接管即关闭旧 bundle） |
| 进程峰值 VmRSS / ru_maxrss | 69.24 MB / 69.24 MB | 54.93 MB / 54.93 MB |
| 请求延迟 p50 / p95 / p99 | 74.2 / 97.3 / **126.8 ms** | 76.0 / 92.9 / **114.2 ms** |
| 请求延迟 max | 197.9 ms | 225.5 ms |
| 换基后阶段 p99 / max | 113.4 / **135.0 ms** | 172.0 / **225.5 ms** |
| 响应数 / 客户端错误 | 1054 / **0** | 1039 / **0** |
| 审计逐 token 复算 | 1054/1054 ✅ | 1039/1039 ✅ |
| 并发故障拒绝 | **5/5** ✅ | **3/3** 坏接管 ✅ |
| 换基动作 | 好 rollout 路由注册 181.6 ms，**无屏障、请求不排队** | 好接管墙钟 264.5 ms = 屏障外先验全量校验 149.1 ms（期间流量继续打旧槽）+ 排空等待 50.2 ms（drain 9 轮）+ 关旧映射/再次门禁/映射新槽/发布约 62.8 ms；`_switching` 临界区内的请求排队窗口合计约 113 ms |

**结论（与设计预期一致）**：

- 双映射 RCU 的权重峰值驻留是分时单槽的 **2.00×**（28.48 vs 14.24 MB），
  多占用的 **14.24 MB 恰好是一份基座**；进程峰值 RSS 高 14.31 MB（69.24 vs 54.93）。
- dual 把「校验+新映射」全部放在旧代服务期间完成，发布只是一次路由字典赋值，
  换基后阶段延迟 max 仅 135 ms，且 v1/v2 补丁可长期共存；代价是过渡窗口两份基座驻留。
- timeshare 把峰值压到一份，但屏障窗口内新请求在条件变量上排队（不报错），
  体现为换基后阶段 max 225.5 ms 的尾延迟尖峰；其 3 个坏接管
  （半截基座 size 门 **9.2 ms**、损坏补丁 sha 门 **147.9 ms**、
  `poetry-1` 配 base-2.0.0 的版本钉 `CompatibilityError` **154.4 ms**）
  全部在进入屏障**之前**的无映射校验阶段被拒，随后代码断言当前基座仍为 `1.0.0`，
  好接管才执行到 `2.0.0`。
- 两种策略下**所有**成功响应都通过同一套磁盘重校验 + token 复算，内存策略的选择
  不影响完整性保证。

### 5. 补丁专属行为：同一基座、有无补丁的 A/B 对照

`scripts/ab_check.py`（产物 `reports/ab_check.json`）对同一基座分别以
`lora=None` 与加载对应补丁各跑一次确定性贪心解码。代表性结果（均为真实权重前向）：

| 提示（base-1.0.0） | 裸基座续写（未挂补丁） | 挂补丁后续写 |
|---|---|---|
| `the bright moon ` | `goot night.\nthe `（通用句式碎片） | +`poetry-1`：`glows high,\nabov` |
| `the soft wind ` | `seis the sea.\nth` | +`poetry-1`：`blows by,\nand st` |
| `the nightingale ` | `rougs is ts the ` | +`poetry-1`：`sings clear,\nto ` |
| `12 + 7 = ` | `atre feaclo dawn` | +`math-1`：`12\n9 * 1 = 1\n1\n1` |
| `9 - 3 = ` | `sts.\nthe ead s r` | +`math-1`：`1\n5 * 1 = 1\n1\n1 ` |
| `6 * 5 = ` | `all.\na blue bird` | +`math-1`：`1\n12 * 1 = 1\n1\n1` |

裸基座的输出是其唯一训练语料（通用短句）的碎片；诗歌补丁把输出完全切换到
押韵诗行的词汇与节奏，算术补丁把输出切换到 `a op b = …` 的算式格式与数字分布。
补丁以加法低秩增量参与计算（`x·Wᵀ + scale·(x·Aᵀ)·Bᵀ`），基座文件在磁盘上
永不被修改——这正是「几个小模型共用一份基础权重、各自加载不同补丁」的直接证据。
算术补丁的多位数精确计算尚不可靠（8 字符窗口 + rank 8 + 180 步、约 1 个 epoch
的小预算所致；其语料 CE 已从 15.67 降到 1.16），但本项目验证的是运行时的
不停服务换基、版本钉、故障隔离、内存取舍与逐条来源审计；模型载荷可随时用
`build_weights.py` 加大步数替换，上述安全结论与生成质量无关。

### 6. 一键复现

```bash
bash scripts/run_all.sh                 # 建 venv→训练→单测→演示→独立审计→内存对比
# 或分步（均使用 .venv/bin/python -I；脚本自行固定单线程 BLAS）：
.venv/bin/python -I scripts/build_weights.py        # 约 20 分钟（--quick 约 1–2 分钟）
.venv/bin/python -I -m unittest discover -s tests   # 7 个测试
.venv/bin/python -I scripts/run_demo.py             # 809 响应演示 + 内置审计
.venv/bin/python -I scripts/verify_reports.py       # 独立进程复核 reports/responses.jsonl
.venv/bin/python -I scripts/bench_memory.py         # 双策略对比 → reports/memory_compare.json
.venv/bin/python -I scripts/ab_check.py              # 可选：同基座 A/B 补丁对照
```

关键证据文件：`reports/demo_report.json`（演示计数/故障事件/内存/审计摘要）、
`reports/responses.jsonl`（809 条带 provenance 的响应）、
`reports/audit_report.json`（独立审计）、`reports/memory_compare.json` 与
`reports/bench/{dual,timeshare}.json`（内存与延迟原始数据）、
`reports/ab_check.json`（A/B 对照）、`reports/build_summary.json`（训练指标与 sha）。

## 设计取舍

- **为什么默认 dual RCU 而不是分时接管**：零中断、请求无排队、多版本补丁可共存；
  代价是过渡窗口（或旧模型长期不下线时）多一份基座驻留。分时接管把峰值压到一份，
  但需要排空屏障，接管窗口内请求排队，且要求同一槽位上的补丁全部兼容新基座。
- **为什么补丁用 LoRA 而不是整份权重**：补丁 ≈ 218 KB vs 基座 ≈ 14.5 MB，
  多个小模型的差异以低秩增量表达；推理时 `(x·Aᵀ)·Bᵀ·scale` 与基座矩阵乘叠加，
  不产生合并权重的额外内存。
- **为什么哈希校验是全量而不是只看 mmap**：半截写入/位腐烂必须在发布前被发现；
  14.5 MB 的 sha256 在本机约几十毫秒，且只在加载路径发生一次。
- **确定性**：贪心解码 + 单线程 BLAS 环境变量保证审计可逐 token 复现；
  随机权重/训练种子固定，构建可复现。
