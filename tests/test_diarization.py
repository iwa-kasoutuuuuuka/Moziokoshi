import os
import subprocess
import sys

import numpy as np

from core.diarization import _mel_banks, kaldi_fbank

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_fbank_shape_matches_kaldi_framing():
    # 25ms窓・10ms間隔 (snip_edges) では 1秒 = 1 + (16000 - 400) // 160 = 98 フレーム
    feats = kaldi_fbank(np.random.default_rng(0).normal(0, 1000, 16000))
    assert feats.shape == (98, 80)
    assert feats.dtype == np.float32
    assert np.isfinite(feats).all()


def test_fbank_too_short_returns_empty():
    assert kaldi_fbank(np.zeros(100)).shape == (0, 80)


def test_fbank_silence_is_floored_not_minus_inf():
    feats = kaldi_fbank(np.zeros(1600))
    assert np.isfinite(feats).all()


def test_mel_banks_shape_and_nyquist_column():
    banks = _mel_banks(80, 512, 16000)
    assert banks.shape == (80, 257)
    assert (banks[:, -1] == 0).all()
    assert (banks >= 0).all() and (banks.max(axis=1) > 0).all()


def test_transcriber_import_does_not_load_backend():
    # 起動を速くするため、core.transcriber の import 時点では faster_whisper / ctranslate2 を読み込まない
    code = ("import sys; import core.transcriber; "
            "print(any(m.split('.')[0] in ('faster_whisper', 'ctranslate2') for m in sys.modules))")
    env = dict(os.environ, MOZIOKOSHI_LOG_DIR="")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                         capture_output=True, text=True, check=True).stdout.strip()
    assert out == "False"
