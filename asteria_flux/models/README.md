# 模型核心代码

按模型架构组织目录：`asteria_flux/models/<architecture>/`。
目录名对应实现架构，不按参数规模、量化格式或权重发布名称重复建立模型。
当前 Qwen3.8 文本权重使用 `qwen3_5` 实现，具体差异由配置控制。

```text
models/
├── __init__.py
└── qwen3_5/
    ├── __init__.py                # 架构包的公开接口
    ├── configuration_gguf.py     # 从 GGUF 元数据恢复文本配置
    ├── configuration_qwen3_5.py   # 独立配置与架构约束
    ├── modeling_qwen3_5.py        # 网络层、前向、模型构造
    ├── loading.py                # GGUF / HF 统一加载入口
    ├── hf_loading.py             # HF 单文件与分片权重加载
    ├── tokenization_hf.py        # HF tokenizer.json 与聊天模板
    ├── gguf_loading.py            # GGUF 权重映射与加载
    ├── tokenization_gguf.py       # 本架构的 tokenizer 与聊天模板
    ├── LICENSE
    └── NOTICE
```

公开接口示例：

```python
from asteria_flux.models.qwen3_5 import Qwen3_5TextConfig, Qwen3_5ForCausalLM, build_model
from asteria_flux.models.qwen3_5 import load_model
```

新增架构时建立同级包，提供独立配置和模型实现，并在包的 `__init__.py` 导出公开接口。
加载器负责该架构的权重名称、形状和布局转换；新增权重版本优先通过配置表达。
目前不引入模型注册器或统一基类，避免在只有一种架构时固定尚未验证的抽象。

运行示例放在 `examples/<architecture>/`；验证和诊断工具放在 `tools/<architecture>/`；
测试放在 `tests/`。核心模块不依赖示例或工具，也不包含命令行入口。
通用生成和采样逻辑位于 `asteria_flux/generate.py`。
