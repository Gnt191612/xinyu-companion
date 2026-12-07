# 可利用的能力模型（高级人工智能课程存档）

本目录存放《高级人工智能》课程（2026 秋）中训练出的 LoRA 适配器、评测记录和训练/评测源码，供心语以后参考复用。

## 先说清楚：能不能直接用在心语上

**不能直接加载。** 这里所有适配器都是在 **openPangu** 基座上训练的；心语用的是 **Qwen2.5**。LoRA 适配器与基座的层结构、词表一一绑定，不能跨基座加载。

对心语真正有用的是：

1. **方法和代码**：只在标签位置计算损失的 SFT、受限标签打分（把分类从“自由生成再解析”改为“候选标签首 token 比 logits”，解析永远成功、分母固定）、截断计错、按完整测试集而非前 100 条下结论等做法，可以直接搬到心语的情感分类器和回复训练上。
2. **中文分类的经验数据**：THUCNews 14 类新闻分类用 11200 条、一轮 LoRA 就能从 5.79% 提到 94.21%，说明 1B 级模型 + 小 LoRA 做中文分类头足够；心语的监督分类器可参考这一配置。
3. **负结果**：数学续训几乎无提升、7B 文案 40 步无可见改善、全量微调在 8 GB 显卡上不可行等，都保留了原始记录，可避免重复踩坑。

若确实要运行这些适配器，需要先下载对应的 openPangu 基座（见 [数据与模型来源.md](数据与模型来源.md)）。

## 能力清单

成绩均来自原始预测文件的独立判分；截断、无效输出一律计错，分母固定。

| 目录 | 能力 | 基座 | 适配器 | 实测效果 |
|---|---|---|---|---|
| `实验五-多任务LoRA/THUCNews新闻分类_LoRA11200条完整一轮_20261027` | 中文新闻 14 类主题分类 | openPangu-Embedded-1B | 26.9 MB | test 1400 条：5.79% → **94.21%**（macro-F1 0.9415）；validation 95.14% |
| `实验五-多任务LoRA/IMDB情感_LoRA_lr2e-5_6000步_最佳_20261101` | 英文影评正/负情感 | openPangu-Embedded-1B | 8.6 MB | 留出测试划分 2500 条：71.00% → **92.04%**（macro-F1 0.9203） |
| `实验七-RAG阅读器/阅读器LoRA_s600_step600_20261103` | 给定段落的抽取式问答（HotpotQA） | openPangu-Embedded-1B | 8.6 MB | dev500：EM 30.0%、F1 0.401（作参照：零样本阅读器在另一套 100 题 distractor 设定下 EM 18%） |
| `实验六-7B文案LoRA/lora_s40_accum16_20261104` | 中文种草文案生成 | openPangu-Embedded-7B-V1.1 | 27.7 MB | 仅 40 步（4-bit NF4 + 梯度累积 16）；5 条前后对照无显著差异，**效果未证明** |
| `实验五-多任务LoRA/LoRA_IMDB100步_20261022` | 英文影评情感（早期 100 步） | openPangu-Embedded-1B | 26.9 MB | 早期流程验证，已被上面的最佳版本取代 |
| `实验五-多任务LoRA/THUCNews_LoRA100步_20261022` | 中文新闻分类（早期 100 步） | openPangu-Embedded-1B | 26.9 MB | 早期流程验证，已被完整一轮版本取代 |
| `实验三-MATH7199数学/MATH7199条恢复_20261028` | 数学推理续训（两轮） | openPangu-Embedded-1B | 26.9 MB ×2 | 固定 28 题验证：基座 9/28 → 第一轮 11/28 → 第二轮仍 11/28；提升很小且样本少，**不足以说明有效**，保留作负结果 |
| `实验五-多任务LoRA/MindSpeed全量194步_20261029` | 昇腾 MindSpeed 全量 SFT 证据 | openPangu-Embedded-1B | 无（仅日志与验收） | 固定 validation 64 题 57/64；权重差分未上传 |
| `实验三-MATH7199数学/官方协议*` | Math500 官方协议评测原始预测 | openPangu-Embedded-1B | — | 评价数据 |

需要注意的口径：

- **IMDB 的 2500 条**是从 IMDB 官方训练集内部按种子 42 留出的测试划分（见 `实验五-多任务LoRA/数据划分记录/IMDB划分_准备记录.json`），不是 IMDB 官方 test。另外 6000 步是在这 2500 条上与 4000、8000 步比较后选出的，92.04% 因此略偏乐观。
- **阅读器**训练时每隔若干步用评测题测过 EM，dev500 的 30% 才是更可信的数字。
- 全部适配器均为 LoRA r=8（q/k/v/o 投影），本机 RTX 4060 8 GB、bf16、SDPA 注意力训练。

## 目录说明

| 路径 | 内容 |
|---|---|
| `基座模型配置-openPangu-Embedded-1B-V1.1-CUDA兼容/` | 1B 的 config、tokenizer 与**改过的建模代码**：去掉无条件的 `torch_npu` 初始化，SentencePiece 改为读取文件字节以兼容 Windows 中文路径。权重未改动，SHA256 见 `兼容说明.json` |
| `基座模型配置-openPangu-Embedded-7B-V1.1/` | 7B 的 config、tokenizer、分片索引与官方校验 |
| `课程源码/` | 实验三（Math500 推理与数学等价判分）、实验五（LoRA/全量 SFT、受限标签评测）、实验六（单卡模拟四卡 QLoRA）、实验七（RAG 各版本、阅读器训练）、实验八（DeepDiver 多智能体工程）的源码；`公共依赖/` 是它们共用的本机运行时与工具函数 |
| `实验七-RAG阅读器/HotpotQA派生数据/` | 阅读器训练与评测用的 HotpotQA 精简样本（CC BY-SA 4.0） |
| `实验五-多任务LoRA/数据划分记录/` | IMDB 与 THUCNews 固定划分的生成说明与 SHA256（划分文件本身未上传） |

源码里的绝对路径（`C:\Users\...`、`D:\Homework_Archive\...`）是当时本机的位置，复用时需改成自己的路径。

## 加载示例

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_dir = "openPangu-Embedded-1B-V1.1"   # 官方权重 + 本目录 CUDA 兼容版代码
adapter = "可利用的能力模型/实验五-多任务LoRA/THUCNews新闻分类_LoRA11200条完整一轮_20261027/checkpoint"

tok = AutoTokenizer.from_pretrained(base_dir, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(base_dir, trust_remote_code=True,
                                             torch_dtype=torch.bfloat16,
                                             attn_implementation="sdpa").to("cuda")
model = PeftModel.from_pretrained(model, adapter).eval()
```

在昇腾 NPU 上必须用 `sdpa`；`eager` 注意力会产生退化输出且不出 EOS。

## 许可

- 本目录的适配器、日志与源码随本仓库许可发布。
- openPangu 基座的代码与配置文件遵循各自目录中的 openPangu 原始 `LICENSE`；基座权重须从官方渠道下载。
- HotpotQA 派生数据遵循 CC BY-SA 4.0；其他数据集未随仓库分发，来源见 [数据与模型来源.md](数据与模型来源.md)。
