import argparse
import os
import subprocess
import sys
import tempfile

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from voice_profile_store import VoiceProfileRegistry


LANGUAGE_LABELS = {
    "zh": "中文",
    "en": "英文",
    "ja": "日文",
}


def find_gpt_sovits_root() -> str:
    candidates = [
        os.path.abspath(os.path.join(SCRIPT_DIR, "..", "GPT-SoVITS")),
        os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "GPT-SoVITS")),
        os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "..", "GPT-SoVITS")),
    ]
    for path in candidates:
        if os.path.exists(os.path.join(path, "GPT_SoVITS", "inference_cli.py")):
            return path
    raise FileNotFoundError("GPT-SoVITS repo not found near LiveTalkingMain")


def build_paths(profile: dict) -> dict:
    profile_dir = profile["profile_dir"]
    trained_assets = profile.get("trained_assets") or {}
    return {
        "gpt_model": trained_assets.get("gpt_model"),
        "sovits_model": trained_assets.get("sovits_model"),
        "ref_audio": trained_assets.get("ref_audio") or os.path.join(profile_dir, "reference", "inference_ref.wav"),
        "ref_text": trained_assets.get("ref_text_file") or os.path.join(profile_dir, "reference", "inference_ref.txt"),
    }


def main() -> None:
    # Convenience CLI for validating a trained voice profile without
    # booting the full LiveTalking web stack.
    parser = argparse.ArgumentParser(description="Speak with a trained GPT-SoVITS voice profile.")
    parser.add_argument("--voice-id", required=True, help="Voice profile id, e.g. female_default")
    parser.add_argument("--text", required=True, help="Text to synthesize")
    parser.add_argument("--output", help="Output wav path. Defaults to tts/voice_profiles/demo_outputs/<voice_id>/output.wav")
    args = parser.parse_args()

    registry = VoiceProfileRegistry()
    profile = registry.resolve(args.voice_id, "gpt-sovits")
    if not profile:
        raise SystemExit(f"Unknown voice id: {args.voice_id}")

    paths = build_paths(profile)
    missing = [key for key, value in paths.items() if not value or not os.path.exists(value)]
    if missing:
        raise SystemExit(f"Missing trained assets for {args.voice_id}: {', '.join(missing)}")

    language_code = (profile.get("tts") or {}).get("language", "zh")
    language_label = LANGUAGE_LABELS.get(language_code, "中文")
    target_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "voice_profiles", "demo_outputs", args.voice_id)
    )
    os.makedirs(target_dir, exist_ok=True)
    output_path = os.path.abspath(args.output) if args.output else os.path.join(target_dir, "output.wav")

    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as tmp:
        tmp.write(args.text)
        target_text_path = tmp.name

    repo_root = find_gpt_sovits_root()
    cli_path = os.path.join(repo_root, "GPT_SoVITS", "inference_cli.py")
    env = os.environ.copy()
    pythonpath = [repo_root, os.path.join(repo_root, "GPT_SoVITS")]
    if env.get("PYTHONPATH"):
        pythonpath.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ";".join(pythonpath)

    cmd = [
        sys.executable,
        cli_path,
        "--gpt_model",
        paths["gpt_model"],
        "--sovits_model",
        paths["sovits_model"],
        "--ref_audio",
        paths["ref_audio"],
        "--ref_text",
        paths["ref_text"],
        "--ref_language",
        language_label,
        "--target_text",
        target_text_path,
        "--target_language",
        language_label,
        "--output_path",
        os.path.dirname(output_path),
    ]

    try:
        subprocess.run(cmd, cwd=repo_root, env=env, check=True)
    finally:
        try:
            os.remove(target_text_path)
        except OSError:
            pass

    print(output_path)


if __name__ == "__main__":
    main()
