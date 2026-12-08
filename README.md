# GLM-4-32B-0414 · HiF8 PTQ

本仓复现 GLM-4-32B-0414 的 BF16 基线和两套 HiF8 W8A8KV8 伪量化配方。历史九项等权掉点为 WL **0.1361 pp**、WY **0.4879 pp**。见 [RESULTS.md](RESULTS.md) 和 [results.csv](results.csv)。

## 1. 配置环境

以下命令都在仓库根目录运行，无需指定模型。历史平台为 Linux aarch64、两张 Ascend 910B2（每卡 64 GB）、CANN 9.0.0、Python 3.11。先安装匹配的 Ascend 驱动、固件和 CANN 工具链；TileLang JIT 还需 `bisheng` 和 C++ 开发工具（Ubuntu 22.04 上用 `g++-12`）。

```bash
# 先把 CANN_ENV 设为本机 CANN 9.0.0 的 set_env.sh 路径
source "${CANN_ENV:?请先设置 CANN 9.0.0 环境脚本路径}"
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps --index-url https://triton-ascend.osinfra.cn/pypi/simple 'triton-ascend==3.2.1'
python -c 'import torch_npu; import triton._C.libtriton.ascend'
```

Triton-Ascend 自带 `triton` 模块；`pip check` 可能提示它声明的通用版 `triton` 缺失，用上面的导入命令确认 Ascend 模块，无需另装通用版。依赖固定了主要版本，未锁定全部传递依赖。新终端需重新激活 CANN 和 `.venv`；用 `python quantize.py --help`、`python evaluate.py --help` 检查入口，正式运行不加 `-O`。

## 2. 下载权重和数据

下载需要访问 Hugging Face；若站点要求登录或接受条款，请使用有权限的账号。运行时从本地读取，不下载权重或数据。使用已有文件时，给两个入口加 `--model-path`；PTQ 的校准集用 `--calibration-data`，评测数据父目录用 `--data-root`。

```bash
hf download zai-org/GLM-4-32B-0414 --revision 077b5c2f5c43bd3239fd605a0600229e8facbd4a --local-dir models/zai-org/GLM-4-32B-0414
hf download cais/mmlu --repo-type dataset --revision c30699e8356da336a370243923dbaf21066bb9fe --local-dir datasets/cais__mmlu
hf download lmlmcat/cmmlu cmmlu_v1_0_1.zip --repo-type dataset --revision efcc940752ea4a1ea94d2727f11f83858d64fc8e --local-dir datasets/haonan-li__cmmlu
python prepare_cmmlu.py datasets/haonan-li__cmmlu/cmmlu_v1_0_1.zip datasets/haonan-li__cmmlu-harness-v1
hf download openai/gsm8k --repo-type dataset --revision 740312add88f781978c0658806c59bc2815b9866 --local-dir datasets/openai__gsm8k
hf download Rowan/hellaswag --repo-type dataset --revision 218ec52e09a7e7462a5400043bb9a69a41d06b76 --local-dir datasets/Rowan__hellaswag
hf download baber/piqa --repo-type dataset --revision 142f6d7367fd9877f0fb3b5734ea6a545f54cdd1 --local-dir datasets/baber__piqa
hf download allenai/winogrande --repo-type dataset --revision 01e74176c63542e6b0bcb004dcdea22d94fb67b5 --local-dir datasets/allenai__winogrande
hf download aps/super_glue --repo-type dataset --revision 3de24cf8022e94f4ee4b9d55a6f539891524d646 --local-dir datasets/aps__super_glue
hf download allenai/ai2_arc --repo-type dataset --revision 210d026faf9955653af8916fad021475a3f00453 --local-dir datasets/allenai__ai2_arc
hf download Salesforce/wikitext --repo-type dataset --revision b08601e04326c79dfdd32d625aee71d232d685c3 --local-dir datasets/Salesforce__wikitext
```

BF16 快照的配置、tokenizer、权重索引与分片清单已和历史本地权重核对；历史运行未记录上游 revision，未逐字节核对全部分片。数据保留[任务配置](configs/benchmark.json)指定的 split 和原始行顺序。GSM8K 的 `main/train` 提供 5-shot 示例；WikiText-2 的 `wikitext-2-raw-v1/train` 用于 PTQ。CMMLU 从 `haonan-li/cmmlu` 迁到 `lmlmcat/cmmlu`，这里用同一 revision 的原始压缩包（CC BY-NC 4.0）；转换应打印 `Prepared 67 CMMLU subjects`，目标目录必须尚不存在。

## 3. 量化和短验

把卡号改为实际分配的两张卡。每条命令使用尚不存在的输出目录。PTQ 从 BF16 原权重和训练数据生成参数，评测另起进程读取同一份权重及参数。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
python quantize.py --recipe wl --output outputs/wl-ptq &&
python evaluate.py --recipe wl --parameters outputs/wl-ptq --output outputs/wl-smoke --smoke
```

PTQ 成功需退出码为 0，且 `parameters.json` 中 `reference.weight_scales_match`、`reference.kc_rules_match` 都为 `true`。文件记录 KC 规则，`scales/` 保存各 Linear 的权重尺度。若摘要不符，脚本保留参数并以非零退出；单看 `PTQ_COMPLETED` 不足以判定成功。

短验预检全部九项评测数据，只评分前 8 道 HellaSwag 和首批 16 道 GSM8K（提示长度超过 1,024 时拆成两个子批）。`summary.json` 的 `status` 应为 `smoke_completed`。短验省略 `--baseline`；如果只做 BF16 短验，改为 `--recipe bf16`、去掉 `--parameters`，另用新输出目录。短验通过只说明评分路径可运行。

## 4. 跑九项全量

```bash
python evaluate.py --recipe bf16 --output outputs/bf16-eval &&
python evaluate.py --recipe wl --parameters outputs/wl-ptq --output outputs/wl-eval --baseline outputs/bf16-eval &&
python quantize.py --recipe wy --output outputs/wy-ptq &&
python evaluate.py --recipe wy --parameters outputs/wy-ptq --output outputs/wy-eval --baseline outputs/bf16-eval
```

`--baseline` 仅用于全量量化评测。传入本模型已标为 `reproduced` 的 BF16 全量输出目录，可额外计算同题差值和未校正的配对 95% 区间；需要保留该目录的逐题输出文件。

每组全量成功应退出 0，且 `summary.json` 中 `status` 为 `reproduced`、`documents` 为 `46908`、`families` 有九项。程序用官方指标逐题复算，并检查题目、提示、目标、批次与逐题对错摘要；量化组还要对上 [reference.json](configs/reference.json) 中的参数参考。验收不要求 logits 或生成文本逐位一致。历史代码已在 Ascend 910B2 通过 BF16 实机评分短验，代表性权重尺度、WL 首个 8 窗拟合块与 K0 迁移误差、WY 训练输入也已核对；本仓版本未在全新环境从零跑完 PTQ 和九项全量。

## 量化口径

W 每输出行、A 每 token，沿 Linear 输入维按 128 元素分组，中心为零。WL 最小化权重重建 MSE，WY 用每个投影的 32 行真实训练输入最小化输出 MSE；A1 动态取 `s=σ`。KC 为 61 层的 K、V 分别从 14 条规则中选参：64 个训练窗拟合、另 64 个窗验证迁移。标定时旧缓存用 K0（`s=0.625σ`，均值中心）；正式生成按选定规则对每个新 token/head 写入缓存。

用 HiF8 码点量化再还原到浮点；均值中心保持实数，不做整数倍吸附或 SmoothQuant。GEMM 仍用 BF16，缓存存浮点重建值。Q/P 不单独量化，embedding、norm、bias、词表输出层不量化。
