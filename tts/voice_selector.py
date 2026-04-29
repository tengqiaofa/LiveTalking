import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from voice_profile_store import VoiceProfileRegistry


def main() -> None:
    # Small local QA tool: choose one trained voice, type text, synthesize,
    # and open the output file without starting the web frontend.
    registry = VoiceProfileRegistry()
    profiles = registry.list_profiles("gpt-sovits")
    trained = [p for p in profiles if p.get("trained_ready")]
    if not trained:
        raise SystemExit("No trained voices are available.")

    print("可选训练音色：")
    for idx, profile in enumerate(trained, start=1):
        print(f"{idx}. {profile['id']} - {profile.get('display_name', profile['id'])}")

    raw_choice = input("请选择音色编号: ").strip()
    choice = int(raw_choice)
    if choice < 1 or choice > len(trained):
        raise SystemExit("无效编号。")

    text = input("请输入要朗读的文字: ").strip()
    if not text:
        raise SystemExit("没有输入文本。")

    profile = trained[choice - 1]
    script_path = os.path.join(SCRIPT_DIR, "say_with_trained_voice.py")
    cmd = [
        sys.executable,
        script_path,
        "--voice-id",
        profile["id"],
        "--text",
        text,
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    output_lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    output_path = output_lines[-1]
    print(f"已生成: {output_path}")
    if os.path.exists(output_path):
        try:
            os.startfile(output_path)
        except OSError:
            pass


if __name__ == "__main__":
    main()
