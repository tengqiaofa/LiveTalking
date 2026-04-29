import json
import os
from typing import Any

from utils.logger import logger


class VoiceProfileRegistry:
    def __init__(self, registry_path: str | None = None, default_voice_id: str | None = None):
        # 音色套件注册表固定放在 tts 目录内，
        # 这样后续只维护音色链路时，不需要碰 server/app/config。
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.registry_path = os.path.abspath(
            registry_path
            or os.getenv("LIVETALKING_TTS_PROFILE_REGISTRY")
            or os.path.join(base_dir, "voice_profiles", "registry.json")
        )
        self.registry_dir = os.path.dirname(self.registry_path)
        self.default_voice_id = default_voice_id or os.getenv("LIVETALKING_DEFAULT_VOICE_ID")

    def _read_json(self, path: str) -> dict[str, Any]:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _load_registry(self) -> dict[str, Any]:
        if not os.path.exists(self.registry_path):
            logger.warning("voice profile registry not found: %s", self.registry_path)
            return {"version": 1, "default_voice_id": self.default_voice_id, "profiles": []}
        data = self._read_json(self.registry_path)
        if not isinstance(data.get("profiles"), list):
            data["profiles"] = []
        return data

    def _resolve_path(self, value: str | None, base_dir: str | None = None) -> str | None:
        if not value:
            return value
        if os.path.isabs(value):
            return value
        return os.path.abspath(os.path.join(base_dir or self.registry_dir, value))

    def _read_text_file(self, path: str | None) -> str | None:
        if not path or not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()

    def _find_latest_file(self, base_dir: str | None, suffixes: tuple[str, ...]) -> str | None:
        # Training exports are versioned by filename or mtime, so runtime binds
        # to the newest weight artifact in each directory.
        if not base_dir or not os.path.isdir(base_dir):
            return None
        candidates = []
        for name in os.listdir(base_dir):
            if name.lower().endswith(suffixes):
                full_path = os.path.join(base_dir, name)
                if os.path.isfile(full_path):
                    candidates.append(full_path)
        if not candidates:
            return None
        candidates.sort(key=lambda item: os.path.getmtime(item), reverse=True)
        return candidates[0]

    def _looks_like_local_asset(self, value: str | None) -> bool:
        # 这里只把“像本地文件路径”的 ref_file 当成资产文件解析。
        # 像 EdgeTTS / Qwen 这种 provider voice 名称，不会误拼成磁盘路径。
        if not value:
            return False
        lowered = value.lower()
        return (
            "/" in value
            or "\\" in value
            or lowered.endswith((".wav", ".mp3", ".m4a", ".flac", ".aac", ".ogg"))
        )

    def _normalize_profile(self, profile: dict[str, Any], plugin_name: str | None, default_voice_id: str | None) -> dict[str, Any]:
        # Convert a human-maintained registry entry into a runtime-ready object
        # with resolved paths, discovered weights and provider overrides applied.
        # 统一把 profile 归一化成“当前插件可直接消费”的结构：
        # - 先取公共 tts 配置
        # - 再叠加当前插件的 tts_overrides
        # - 最后把相对路径转成绝对路径
        normalized = dict(profile)
        voice_id = normalized.get("id", "")
        profile_dir = self._resolve_path(
            normalized.get("profile_dir", f"./profiles/{voice_id}")
        )
        normalized["profile_dir"] = profile_dir

        common_tts = dict(normalized.get("tts") or {})
        provider_overrides = dict((normalized.get("tts_overrides") or {}).get(plugin_name or "", {}))
        resolved_tts = dict(common_tts)
        resolved_tts.update(provider_overrides)

        trained_assets = {}
        training_root = self._resolve_path("./training_output/gpt_sovits", profile_dir)
        if training_root:
            gpt_weights_dir = self._resolve_path("./training_output/gpt_sovits/gpt_weights", profile_dir)
            sovits_weights_dir = self._resolve_path("./training_output/gpt_sovits/sovits_weights", profile_dir)
            gpt_model = self._find_latest_file(gpt_weights_dir, (".ckpt",))
            sovits_model = self._find_latest_file(sovits_weights_dir, (".pth",))
            inference_ref_wav = self._resolve_path("./reference/inference_ref.wav", profile_dir)
            inference_ref_txt = self._resolve_path("./reference/inference_ref.txt", profile_dir)
            if gpt_model and os.path.exists(gpt_model):
                trained_assets["gpt_model"] = gpt_model
            if sovits_model and os.path.exists(sovits_model):
                trained_assets["sovits_model"] = sovits_model
            if inference_ref_wav and os.path.exists(inference_ref_wav):
                trained_assets["ref_audio"] = inference_ref_wav
            if inference_ref_txt and os.path.exists(inference_ref_txt):
                trained_assets["ref_text_file"] = inference_ref_txt
                trained_assets["ref_text"] = self._read_text_file(inference_ref_txt)
        normalized["trained_assets"] = trained_assets
        normalized["trained_ready"] = bool(
            trained_assets.get("gpt_model")
            and trained_assets.get("sovits_model")
            and trained_assets.get("ref_audio")
            and trained_assets.get("ref_text")
        )

        if plugin_name == "gpt-sovits" and normalized["trained_ready"]:
            resolved_tts["ref_file"] = trained_assets["ref_audio"]
            resolved_tts["ref_text_file"] = trained_assets["ref_text_file"]
            resolved_tts["ref_text"] = trained_assets["ref_text"]
            resolved_tts["trained_gpt_model"] = trained_assets["gpt_model"]
            resolved_tts["trained_sovits_model"] = trained_assets["sovits_model"]

        raw_ref_file = resolved_tts.get("ref_file")
        if self._looks_like_local_asset(raw_ref_file):
            candidate = self._resolve_path(raw_ref_file, profile_dir)
            if candidate and os.path.exists(candidate):
                resolved_tts["ref_file"] = candidate
            else:
                resolved_tts["expected_ref_file"] = candidate
                resolved_tts.pop("ref_file", None)

        raw_ref_text_file = resolved_tts.get("ref_text_file")
        if raw_ref_text_file:
            ref_text_file = self._resolve_path(raw_ref_text_file, profile_dir)
            resolved_tts["ref_text_file"] = ref_text_file
            resolved_tts.setdefault("ref_text", self._read_text_file(ref_text_file))

        reference = dict(normalized.get("reference") or {})
        reference_audio = self._resolve_path(reference.get("audio"), profile_dir)
        reference_text_file = self._resolve_path(reference.get("text_file"), profile_dir)
        reference_text = reference.get("text") or self._read_text_file(reference_text_file)
        if reference_audio:
            reference["audio"] = reference_audio
        if reference_text_file:
            reference["text_file"] = reference_text_file
        if reference_text:
            reference["text"] = reference_text
        normalized["reference"] = reference

        if not resolved_tts.get("ref_text") and reference.get("text"):
            resolved_tts["ref_text"] = reference["text"]

        training = dict(normalized.get("training") or {})
        for key in ("dataset_dir", "workspace_dir", "output_dir"):
            if training.get(key):
                training[key] = self._resolve_path(training[key], profile_dir)
        normalized["training"] = training

        normalized["tts"] = resolved_tts
        normalized["is_default"] = voice_id == default_voice_id
        normalized["reference_ready"] = bool(reference.get("audio") and os.path.exists(reference["audio"]))
        normalized["training_ready"] = normalized["reference_ready"]
        return normalized

    def resolve(self, voice_id: str | None = None, plugin_name: str | None = None) -> dict[str, Any] | None:
        registry = self._load_registry()
        resolved_voice_id = voice_id or registry.get("default_voice_id") or self.default_voice_id
        for profile in registry["profiles"]:
            if profile.get("id") == resolved_voice_id:
                return self._normalize_profile(profile, plugin_name, registry.get("default_voice_id"))
        return None

    def list_profiles(self, plugin_name: str | None = None) -> list[dict[str, Any]]:
        registry = self._load_registry()
        default_voice_id = registry.get("default_voice_id") or self.default_voice_id
        return [
            self._normalize_profile(profile, plugin_name, default_voice_id)
            for profile in registry["profiles"]
        ]
