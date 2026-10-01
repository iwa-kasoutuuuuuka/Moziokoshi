"""テスト用の共通設定。

faster_whisper / PySide6 は重く、GPUやGUI環境も不要なテスト対象ではないため、
未インストールの環境ではダミーモジュールに差し替えて純粋なロジックだけをテストする。
"""
import os
import sys
import types
import importlib.util

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


class _Signal:
    def __init__(self, *args):
        pass


def _stub(name, **attrs):
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod


if importlib.util.find_spec('faster_whisper') is None:
    _stub('faster_whisper', WhisperModel=object)

if importlib.util.find_spec('PySide6') is None:
    _stub('PySide6')
    _stub('PySide6.QtCore', QObject=object, Signal=_Signal)
