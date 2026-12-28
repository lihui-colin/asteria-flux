# 推理示例

按模型架构组织为 `examples/<model_type>/`，与 `asteria_flux/models/<model_type>/` 对应。
新增模型时建立独立目录；可复用的生成和采样逻辑放在库中。

当前 `qwen3_5/generate.py` 支持 Qwen3.5/Qwen3.8 文本架构，默认加载本地 Qwen3.8 GGUF。

在仓库根目录运行：

```bash
conda run --no-capture-output -n py312 python -m examples.qwen3_5.generate \
  --prompt '只回答城市名：法国的首都是哪里？' \
  --max-new-tokens 4
```

完整参数和已加载模型的 Python 调用方式见 [生成说明](../docs/generation.md)。

结构构造示例：`conda run -n py312 python -m examples.qwen3_5.build_model`。
模型核心的扩展约定见 [models 目录说明](../asteria_flux/models/README.md)。
