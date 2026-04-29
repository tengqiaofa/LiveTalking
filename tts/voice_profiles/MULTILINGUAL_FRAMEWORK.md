# 多语言音色框架

这个框架的目标是把“后续新增一个国家语言音色”这件事变成固定动作，而不是每次都临时搭目录。

## 核心分层

- `profiles/`
  - 训练工作目录
  - 每个 `profile_id` 一套
  - 放原始数据、参考音频、预处理结果、训练输出
- `voice_library/`
  - 对外展示和集中归档目录
  - 按语言分组，再按“女音色/男音色”存放
- `model_hub/`
  - 共享模型仓
  - 后续可以放基础模型、语言包、可复用导出模型
- `language_framework.json`
  - 多语言蓝图
  - 统一管理语言代码、目录名、默认男女音色命名

## 已预置的语言

- 中文
- 英文
- 日语
- 韩语
- 西班牙语
- 法语
- 德语
- 阿拉伯语

其中中文和英文已经是实际训练完成状态，其他语言已预置好框架和模板目录。

## 一键补齐脚手架

运行下面的脚本会根据 `language_framework.json` 自动补齐缺失目录和模板：

```powershell
python D:\Software\LiveTalkingMain\tts\bootstrap_voice_framework.py
```

这个脚本会做三件事：

1. 补齐 `model_hub/` 目录结构
2. 补齐 `profiles/` 下各语言男女音色的训练模板目录
3. 更新 `voice_library/index.json`，让语言库状态一目了然

## 后续新增一个新语言时怎么做

1. 在 `language_framework.json` 里新增语言定义
2. 给该语言补两个默认音色：
   - 女声
   - 男声
3. 再运行一次 `bootstrap_voice_framework.py`

脚手架会自动生成：

- `profiles/<profile_id>/...`
- `voice_library/<语言>/<音色名>/...`
- `voice_info.json`
- `profile_blueprint.json`

## 训练完成后的推荐动作

1. 把训练输出放入 `profiles/<profile_id>/training_output/`
2. 把参考音频和数据摘要同步到 `voice_library/<语言>/<音色名>/`
3. 在 `registry.json` 中补一个可运行的 `voice_id`
4. 将 `voice_library/index.json` 中对应音色状态更新为 `trained`

## 推荐约定

- `female_xx_default` / `male_xx_default`
  - 作为语言默认男女音色的 `profile_id`
- 运行时展示名：
  - `默认-日语-女`
  - `默认-法语-男`
- 归档目录展示名：
  - `女音色-日（日语）`
  - `男音色-法（法语）`
