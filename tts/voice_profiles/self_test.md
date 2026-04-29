# TTS 自测步骤

## 目标

覆盖短句、长句、中断、插件切换、男女音色切换，以及英语平台最小可用性验证。

## 启动

1. 启动数字人服务：
   `python app.py --model wav2lip --transport webrtc --tts edgetts --listenport 18010`
2. 打开页面并建立连接。

## 基础播报

1. 发送短句，确认有 `start/end`。
2. 连续发送 20 句，确认每句都有 `start/end`，且无乱序。
3. 发送一条长句，确认末尾无丢字、无明显重复、无长时间卡顿。

## 中断验证

1. 先发送一条较长文本。
2. 在播报中途调用 `/interrupt_talk`。
3. 确认旧句后续音频不再继续输出。
4. 再发新句，确认新句可以正常播报。

## 音色切换

1. 用 `tts.voice_id=female_default` 发句子。
2. 用 `tts.voice_id=male_default` 发句子。
3. 确认日志中 `voice_id` 与实际播报一致。

## 插件切换

1. 先用 `edgetts` 验证基础稳定性。
2. 再切到 `gpt-sovits`，并确保对应 profile 已补齐 `reference/ref.wav` 与 `reference/ref.txt`。
3. 确认切换后不会崩溃，且 `start/end` 行为一致。

## 英语平台最小验证

1. 发送英语测试句。
2. 若使用英文音色 profile，确认读音不出现明显中文腔异常。
3. 记录英文场景下的吞字、断句和延迟问题。
