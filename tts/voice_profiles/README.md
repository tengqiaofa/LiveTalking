# TTS Voice Profiles

This folder keeps voice suites inside `tts/` so runtime voice selection can be managed without touching server or config files.

## How to use

Send the existing `tts` payload with a `voice_id`:

```json
{
  "type": "echo",
  "text": "你好，欢迎来到直播间",
  "tts": {
    "voice_id": "female_default"
  }
}
```

You can also switch to:

```json
{
  "tts": {
    "voice_id": "male_default"
  }
}
```

English starter suites are also available:

```json
{
  "tts": {
    "voice_id": "female_en_default"
  }
}
```

## Current behavior

- `edgetts`: works immediately with built-in Chinese and English male/female voice names
- `azuretts` / `qwentts`: also have starter voice mappings
- `gpt-sovits` / `cosyvoice` / `xtts` / `indextts2`: look for `reference/ref.wav` and `reference/ref.txt` inside each profile

## Training workflow

1. Put the target speaker's clean prompt clip into `reference/ref.wav`
2. Put the exact transcript into `reference/ref.txt`
3. Put cleaned multi-sample training material into `dataset/`
4. Save preprocessing outputs in `workspace/`
5. Save trained checkpoints or exported inference assets in `training_output/`
6. Keep using the same `voice_id`; the runtime side will pick up the profile assets

## Multilingual framework

We now keep a reusable multilingual scaffold here so future language expansion can be done without rebuilding the folder layout each time.

- `language_framework.json`: language blueprint
- `MULTILINGUAL_FRAMEWORK.md`: expansion and naming guide
- `model_hub/`: shared model storage for base models and exported fine-tunes
- `voice_library/`: published or planned language-grouped voice packages

Bootstrap or refresh the scaffold with:

```powershell
python D:\Software\LiveTalkingMain\tts\bootstrap_voice_framework.py
```
