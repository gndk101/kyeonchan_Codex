"""현장 키트 명령 하나로 쓰기 (더블클릭 파일 없이, 명령 프롬프트에서).

  python field_kit\\kit.py check       설치 확인 (필요한 패키지가 있는지)
  python field_kit\\kit.py practice    연습: 가상 자료로 한 번 돌려 보기
  python field_kit\\kit.py run         실제: field_kit\\my_data 폴더로 실행
  python field_kit\\kit.py run D:\\자료  다른 폴더로 실행
"""
import importlib
import os
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parent
ROOT = KIT.parent
sys.path.insert(0, str(ROOT))        # 설치(pip install -e) 없이도 apm_point 를 찾는다
sys.path.insert(0, str(KIT))

NEEDED = {"numpy": "numpy", "scipy": "scipy", "PIL": "Pillow", "yaml": "PyYAML"}


def check() -> bool:
    missing = []
    for mod, pkg in NEEDED.items():
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(pkg)
    print(f"Python {sys.version.split()[0]}")
    if sys.version_info < (3, 10):
        print("[중단] Python 3.10 이상이 필요합니다. IT 에 설치를 요청해 주세요.")
        return False
    if missing:
        print("[설치 필요] 없는 패키지:", ", ".join(missing))
        print("  명령 프롬프트에 아래 한 줄을 붙여넣으세요:")
        print(f"  python -m pip install {' '.join(missing)}")
        print("  사내망에서 막히면 이 화면 내용과 Python 버전을 Claude 에게 보내 주세요.")
        return False
    print("[OK] 준비 완료")
    return True


def open_folder(p: Path) -> None:
    if os.name == "nt" and p.exists():
        os.startfile(str(p))  # noqa: S606  (윈도우 탐색기로 결과 폴더 열기)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else "help"
    if cmd == "check":
        return 0 if check() else 1
    if cmd in ("practice", "run"):
        if not check():
            return 1
        from apm_point import fieldkit
        if cmd == "practice":
            import make_practice
            folder = KIT / "practice"
            make_practice.main(folder)
        else:
            folder = Path(argv[1]) if len(argv) > 1 else KIT / "my_data"
        rc = fieldkit.main([str(folder)])
        open_folder(folder / "result")
        return rc
    print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
