# 可利用的能力模型

本目录收录《高级人工智能》课程产出的 LoRA 能力适配器与基座配置，与心语对话系统（Qwen2.5 + LoRA 架构）同源，可直接复用其训练/推理管线。

## 能力清单

| 目录 | 能力 | 基座 | LoRA 适配器 |
|------|------|------|------------|
| 实验五-多任务LoRA/LoRA_IMDB100步_20261022 | IMDB 影评情感分析 | openPangu-Embedded-7B | adapter_model.safetensors（27.5 MB）|
| 实验五-多任务LoRA/THUCNews_LoRA100步_20261022 | THUCNews 新闻分类 | openPangu-Embedded-7B | adapter_model.safetensors（27.5 MB）|
| 实验五-多任务LoRA/恢复机制载入验收_20261022 | 断点恢复机制验证 | openPangu-Embedded-7B | adapter_model.safetensors（27.5 MB）|
| 实验五-多任务LoRA/MindSpeed全量194步_20261029 | MindSpeed 全量训练证据（194 步） | openPangu-Embedded-7B | 训练日志与验收材料 |
| 实验三-MATH7199数学/MATH7199条恢复_20261028 | MATH7199 数学推理（接续训练 + 第二轮低学习率 450 步） | openPangu-Embedded-7B | adapter_model.safetensors ×2（27.5 MB）|
| 实验三-MATH7199数学/官方协议* | Math500 官方协议评测（原始预测/逐题对照） | openPangu-Embedded-7B | 评价数据 |

## 基座模型

`基座模型配置-openPangu-Embedded-7B-V1.1/`：openPangu-Embedded-7B-V1.1 的 config、tokenizer、generation_config 与权重校验文件。**模型权重本体请从华为官方渠道下载**（本目录仅含可复现微调的配置资产）。

## 使用方式

1. 下载 openPangu-Embedded-7B-V1.1 权重，替换/对照 `基座模型配置` 中的 config
2. 使用 peft 加载对应 LoRA 适配器：
   ```python
   from peft import PeftModel
   model = PeftModel.from_pretrained(base_model, "可利用的能力模型/实验五-多任务LoRA/LoRA_IMDB100步_20261022/checkpoint")
   ```
3. 训练日志（真实训练日志.jsonl）与评价数据（原始预测.jsonl）可用于复现验证

## 许可

- LoRA 适配器与训练产物：随本仓库许可
- openPangu 基座：遵循华为原模型许可
