import os
import pytest
from core.transcriber import Transcriber, calc_progress, format_timestamp


class TestFormatTimestamp:
    @pytest.mark.parametrize('seconds, sep, expected', [
        (0, ',', '00:00:00,000'),
        (0.1, ',', '00:00:00,100'),
        (3723.456, ',', '01:02:03,456'),
        (3723.456, '.', '01:02:03.456'),
        (59.9996, ',', '00:01:00,000'),      # ミリ秒の繰り上がり
        (3599.9999, ',', '01:00:00,000'),    # 時への繰り上がり
    ])
    def test_format(self, seconds, sep, expected):
        assert format_timestamp(seconds, sep) == expected


class TestCalcProgress:
    def test_midway(self):
        assert calc_progress(50, 100) == 50

    def test_never_reaches_100(self):
        # 100%は話者分離・出力が終わってから呼び出し側が設定する
        assert calc_progress(100, 100) == 99
        assert calc_progress(150, 100) == 99

    def test_zero_total(self):
        assert calc_progress(10, 0) == 0

    def test_negative_is_clamped(self):
        assert calc_progress(-5, 100) == 0

    def test_monotonic(self):
        values = [calc_progress(t, 600) for t in range(0, 601, 30)]
        assert values == sorted(values)


SEGMENTS = [
    {'start': 0.0, 'end': 1.5, 'text': ' こんにちは '},
    {'start': 3723.456, 'end': 3725.0, 'text': 'さようなら'},
]


@pytest.fixture
def export(tmp_path):
    # __init__ はモデル読み込みを行うので呼ばずに、出力処理だけをテストする
    t = Transcriber.__new__(Transcriber)
    t._export_results('C:/in/sample.wav', str(tmp_path), ['txt', 'srt', 'vtt', 'timestamp_txt'], 'ja', SEGMENTS)
    return tmp_path


def _read(path):
    with open(path, encoding='utf-8') as f:
        return f.read()


class TestExportResults:
    def test_creates_all_files(self, export):
        assert sorted(os.listdir(export)) == [
            'sample_ja.srt', 'sample_ja.txt', 'sample_ja.vtt', 'sample_ja_timestamp.txt']

    def test_txt(self, export):
        assert _read(export / 'sample_ja.txt') == 'こんにちは\nさようなら\n'

    def test_srt(self, export):
        assert _read(export / 'sample_ja.srt') == (
            '1\n00:00:00,000 --> 00:00:01,500\nこんにちは\n\n'
            '2\n01:02:03,456 --> 01:02:05,000\nさようなら\n\n')

    def test_vtt(self, export):
        text = _read(export / 'sample_ja.vtt')
        assert text.startswith('WEBVTT\n\n')
        assert '01:02:03.456 --> 01:02:05.000\nさようなら' in text

    def test_timestamp_txt(self, export):
        assert _read(export / 'sample_ja_timestamp.txt') == (
            '[00:00:00] こんにちは\n[01:02:03] さようなら\n')

    def test_only_requested_formats(self, tmp_path):
        t = Transcriber.__new__(Transcriber)
        t._export_results('x.wav', str(tmp_path), ['txt'], 'en', SEGMENTS)
        assert os.listdir(tmp_path) == ['x_en.txt']


class _Seg:
    def __init__(self, start, end, text):
        self.start, self.end, self.text = start, end, text


class _FakeModel:
    def transcribe(self, audio, **kwargs):
        return (s for s in [_Seg(0, 1, 'いち'), _Seg(1, 2, 'に'), _Seg(2, 3, 'さん')]), None


class TestCancel:
    @pytest.fixture
    def transcriber(self, tmp_path, monkeypatch):
        import core.transcriber as mod
        monkeypatch.setattr(mod, 'get_audio_chunks',
                            lambda path, ffmpeg: [{'data': [0.0] * 48000, 'start_time': 0.0}])
        t = Transcriber.__new__(Transcriber)
        t.model, t.pipeline, t.assistant_model = _FakeModel(), None, None
        t._speculative_supported = False
        t.app_dir, t.ffmpeg_path = str(tmp_path), 'ffmpeg'
        return t

    def test_runs_to_completion_without_cancel(self, transcriber, tmp_path):
        assert transcriber.transcribe_file('a.wav', str(tmp_path), ['txt'], enable_replace=False) is True
        assert _read(tmp_path / 'a_ja.txt') == 'いち\nに\nさん\n'

    def test_cancel_stops_mid_file_without_output(self, transcriber, tmp_path):
        from core.transcriber import TranscriptionCancelled
        seen = []
        with pytest.raises(TranscriptionCancelled):
            transcriber.transcribe_file('a.wav', str(tmp_path), ['txt'], enable_replace=False,
                                        segment_callback=seen.append,
                                        cancel_check=lambda: len(seen) >= 1)
        assert seen == ['いち']
        assert os.listdir(tmp_path) == []
