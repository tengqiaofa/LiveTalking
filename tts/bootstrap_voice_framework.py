import json
from datetime import datetime
from pathlib import Path


TTS_DIR = Path(__file__).resolve().parent
VOICE_PROFILES_DIR = TTS_DIR / "voice_profiles"
FRAMEWORK_PATH = VOICE_PROFILES_DIR / "language_framework.json"
PROFILES_DIR = VOICE_PROFILES_DIR / "profiles"
VOICE_LIBRARY_DIR = VOICE_PROFILES_DIR / "voice_library"
MODEL_HUB_DIR = VOICE_PROFILES_DIR / "model_hub"


def read_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_text_if_missing(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(content, encoding="utf-8")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def touch_keep(path: Path) -> None:
    write_text_if_missing(path / ".gitkeep", "")


def infer_status(profile_dir: Path) -> str:
    gpt = next((profile_dir / "training_output" / "gpt_sovits" / "gpt_weights").glob("*.ckpt"), None)
    sovits = next((profile_dir / "training_output" / "gpt_sovits" / "sovits_weights").glob("*.pth"), None)
    ref_wav = profile_dir / "reference" / "ref.wav"
    ref_txt = profile_dir / "reference" / "ref.txt"
    if gpt and sovits:
        return "trained"
    if ref_wav.exists() and ref_txt.exists():
        return "ready_for_training"
    return "planned"


def build_relative_windows_path(source: Path, target: Path) -> str:
    rel = target.relative_to(source.parent)
    return str(rel).replace("/", "\\")


def ensure_model_hub(framework: dict) -> None:
    # model_hub is the shared storage layer for reusable base models and
    # exported fine-tuned artifacts across many languages and voices.
    ensure_dir(MODEL_HUB_DIR)
    readme_lines = [
        "# 多语言训练模型仓",
        "",
        "这里统一存放后续多语言训练时会复用的基础模型、导出模型和共享资源。",
        "",
        "目录约定：",
    ]
    index = {"version": 1, "engines": []}
    for engine in framework.get("model_engines", []):
        engine_dir = MODEL_HUB_DIR / engine["id"]
        ensure_dir(engine_dir / "base_models")
        ensure_dir(engine_dir / "language_packs")
        ensure_dir(engine_dir / "finetuned_exports")
        touch_keep(engine_dir / "base_models")
        touch_keep(engine_dir / "language_packs")
        touch_keep(engine_dir / "finetuned_exports")
        write_text_if_missing(
            engine_dir / "README.md",
            (
                f"# {engine['display_name']}\n\n"
                "## 用途\n"
                "- `base_models`: 官方或通用基础模型\n"
                "- `language_packs`: 语言相关的字典、前端处理资源、分词配置\n"
                "- `finetuned_exports`: 训练完成后沉淀的可复用模型导出物\n"
            ),
        )
        readme_lines.append(f"- `{engine['id']}`")
        index["engines"].append(
            {
                "id": engine["id"],
                "display_name": engine["display_name"],
                "base_models_dir": f"./{engine['id']}/base_models",
                "language_packs_dir": f"./{engine['id']}/language_packs",
                "finetuned_exports_dir": f"./{engine['id']}/finetuned_exports",
            }
        )
    write_text_if_missing(MODEL_HUB_DIR / "README.md", "\n".join(readme_lines) + "\n")
    write_json(MODEL_HUB_DIR / "index.json", index)


def ensure_profile_template(language: dict, voice: dict, engine_id: str) -> None:
    # Create the per-voice working skeleton used during dataset prep,
    # preprocessing, training and later runtime resolution.
    engine_dir_name = engine_id.replace("-", "_")
    profile_dir = PROFILES_DIR / voice["profile_id"]
    ensure_dir(profile_dir / "dataset" / "raw")
    ensure_dir(profile_dir / "dataset" / "wav32k")
    ensure_dir(profile_dir / "reference")
    ensure_dir(profile_dir / "workspace")
    ensure_dir(profile_dir / "training_output" / engine_dir_name / "gpt_weights")
    ensure_dir(profile_dir / "training_output" / engine_dir_name / "sovits_weights")
    touch_keep(profile_dir / "dataset" / "raw")
    touch_keep(profile_dir / "dataset" / "wav32k")
    touch_keep(profile_dir / "reference")
    touch_keep(profile_dir / "workspace")
    touch_keep(profile_dir / "training_output" / engine_dir_name / "gpt_weights")
    touch_keep(profile_dir / "training_output" / engine_dir_name / "sovits_weights")

    write_text_if_missing(
        profile_dir / "dataset" / "README.md",
        (
            f"# {voice['profile_id']} 数据集说明\n\n"
            "- `raw/`: 原始采集音频\n"
            "- `wav32k/`: 统一采样率后的训练音频\n"
            "- `metadata.csv`: 训练样本清单\n"
            "- `metadata.json`: 数据集摘要\n"
        ),
    )
    write_text_if_missing(
        profile_dir / "workspace" / "README.md",
        (
            f"# {voice['profile_id']} 工作区\n\n"
            "这里存放切分、中间特征、预处理结果和临时训练文件。\n"
        ),
    )
    write_text_if_missing(
        profile_dir / "training_output" / "README.md",
        (
            f"# {voice['profile_id']} 训练输出\n\n"
            f"当前默认引擎：`{engine_id}`\n"
            "- `gpt_weights/`: GPT 权重\n"
            "- `sovits_weights/`: SoVITS 权重\n"
        ),
    )

    blueprint = {
        "profile_id": voice["profile_id"],
        "runtime_display_name": voice["runtime_display_name"],
        "language": {
            "code": language["id"],
            "name": language["display_name"],
            "tts_language": language.get("tts_language", language["id"]),
        },
        "gender": voice["gender"],
        "status": infer_status(profile_dir),
        "training_engine": engine_id,
        "recommended_reference_files": ["reference/ref.wav", "reference/ref.txt"],
        "recommended_inference_files": ["reference/inference_ref.wav", "reference/inference_ref.txt"],
    }
    write_json(profile_dir / "profile_blueprint.json", blueprint)


def ensure_library_voice(language: dict, voice: dict, engine_id: str) -> dict:
    # voice_library is the human-facing archive view: one folder per published
    # voice, with references, metadata and training outputs grouped together.
    engine_dir_name = engine_id.replace("-", "_")
    language_dir = VOICE_LIBRARY_DIR / language["library_dir"]
    ensure_dir(language_dir)
    write_text_if_missing(
        language_dir / "README.md",
        (
            f"# {language['display_name']} 音色库\n\n"
            "这个目录用于集中保存该语言下已经训练完成或准备训练的音色包。\n"
        ),
    )

    voice_dir = language_dir / voice["library_display_name"]
    ensure_dir(voice_dir / "dataset")
    ensure_dir(voice_dir / "reference")
    ensure_dir(voice_dir / "training_output")
    touch_keep(voice_dir / "dataset")
    touch_keep(voice_dir / "reference")
    touch_keep(voice_dir / "training_output")

    profile_dir = PROFILES_DIR / voice["profile_id"]
    status = infer_status(profile_dir)
    voice_info_path = voice_dir / "voice_info.json"
    if voice_info_path.exists():
        voice_info = read_json(voice_info_path, {})
        voice_info["profile_id"] = voice["profile_id"]
        voice_info["display_name"] = voice["library_display_name"]
        voice_info["runtime_display_name"] = voice["runtime_display_name"]
        voice_info["language"] = {
            "code": language["id"],
            "name": language["display_name"],
        }
        voice_info["gender"] = voice["gender"]
        voice_info["status"] = status
        voice_info["training_engine"] = engine_id
        voice_info["reference"] = {
            "wav": ".\\reference\\ref.wav",
            "text": ".\\reference\\ref.txt",
        }
        voice_info["dataset"] = {
            "metadata_csv": ".\\dataset\\metadata.csv",
            "metadata_json": ".\\dataset\\metadata.json",
        }
        voice_info["training_output"] = {
            "root": f".\\training_output\\{engine_dir_name}",
            "note": "权重以实际目录中的模型文件为准",
        }
        voice_info["source_profile_dir"] = f".\\profiles\\{voice['profile_id']}"
        voice_info.setdefault("published_at", "")
    else:
        published_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S") if status == "trained" else ""
        voice_info = {
            "profile_id": voice["profile_id"],
            "display_name": voice["library_display_name"],
            "runtime_display_name": voice["runtime_display_name"],
            "language": {
                "code": language["id"],
                "name": language["display_name"],
            },
            "gender": voice["gender"],
            "status": status,
            "training_engine": engine_id,
            "reference": {
                "wav": ".\\reference\\ref.wav",
                "text": ".\\reference\\ref.txt",
            },
            "dataset": {
                "metadata_csv": ".\\dataset\\metadata.csv",
                "metadata_json": ".\\dataset\\metadata.json",
            },
            "training_output": {
                "root": f".\\training_output\\{engine_dir_name}",
                "note": "权重以实际目录中的模型文件为准",
            },
            "source_profile_dir": f".\\profiles\\{voice['profile_id']}",
            "published_at": published_at,
        }
    write_json(voice_info_path, voice_info)

    write_text_if_missing(
        voice_dir / "README.md",
        (
            f"# {voice['library_display_name']}\n\n"
            "## 状态\n"
            f"- 当前状态：`{status}`\n"
            "\n"
            "## 后续训练步骤\n"
            "1. 将参考音频放入 `reference/ref.wav`\n"
            "2. 将参考文本放入 `reference/ref.txt`\n"
            "3. 将训练元数据写入 `dataset/metadata.csv`\n"
            "4. 训练输出统一沉淀到 `training_output/`\n"
        ),
    )
    return {
        "profile_id": voice["profile_id"],
        "display_name": voice["library_display_name"],
        "folder": f"./{language['library_dir']}/{voice['library_display_name']}",
        "status": status,
        "runtime_display_name": voice["runtime_display_name"],
        "gender": voice["gender"],
    }


def update_voice_library_index(framework: dict) -> None:
    existing = read_json(VOICE_LIBRARY_DIR / "index.json", {"version": 1, "languages": []})
    existing_map = {}
    for language in existing.get("languages", []):
        existing_map[language.get("id")] = language

    languages = []
    engine_id = framework.get("training_engine_default", "gpt_sovits")
    for language in framework.get("languages", []):
        voice_entries = []
        for voice in language.get("voices", []):
            ensure_profile_template(language, voice, engine_id)
            voice_entries.append(ensure_library_voice(language, voice, engine_id))

        prev = existing_map.get(language["id"], {})
        languages.append(
            {
                "id": language["id"],
                "display_name": language["display_name"],
                "library_dir": f"./{language['library_dir']}",
                "status": language.get("status", prev.get("status", "planned")),
                "voices": voice_entries,
            }
        )

    write_json(VOICE_LIBRARY_DIR / "index.json", {"version": 2, "languages": languages})


def main() -> None:
    # Bootstrap the multilingual voice framework from one JSON blueprint so
    # future languages can be added quickly and consistently.
    framework = read_json(FRAMEWORK_PATH, {})
    ensure_model_hub(framework)
    update_voice_library_index(framework)
    print("voice framework bootstrap completed")


if __name__ == "__main__":
    main()
