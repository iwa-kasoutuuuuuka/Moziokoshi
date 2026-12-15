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


class TestEmptySegments:
    def test_segment_emptied_by_filler_removal_is_dropped(self, tmp_path, monkeypatch):
        import core.transcriber as mod

        class Model:
            def transcribe(self, audio, **kwargs):
                return iter([_Seg(0, 1, 'えーっと'), _Seg(1, 2, '今日は')]), None

        monkeypatch.setattr(mod, 'get_audio_chunks', lambda path, ffmpeg: [{'data': [0.0] * 32000, 'start_time': 0.0}])
        (tmp_path / 'filler_dict.txt').write_text('えーっと' + chr(10), encoding='utf-8')
        t = Transcriber.__new__(Transcriber)
        t.model, t.pipeline, t.assistant_model = Model(), None, None
        t._speculative_supported = False
        t.app_dir, t.ffmpeg_path = str(tmp_path), 'ffmpeg'
        out = tmp_path / 'out'
        out.mkdir()
        assert t.transcribe_file('a.wav', str(out), ['srt'], enable_filler=True, enable_replace=False)
        assert _read(out / 'a_ja.srt') == '1' + chr(10) + '00:00:01,000 --> 00:00:02,000' + chr(10) + '今日は' + chr(10) * 2


class TestBatchSize:
    @pytest.mark.parametrize('vram, expected', [(4, 0), (7.9, 0), (8, 8), (11.9, 8), (12, 16), (24, 16)])
    def test_by_vram(self, vram, expected):
        from core.transcriber import batch_size_for_vram
        assert batch_size_for_vram(vram) == expected


class _DSeg:
    def __init__(self, start, end, speaker):
        self.start, self.end, self.speaker = start, end, speaker


class TestAssignSpeakers:
    def test_max_overlap_and_nearest(self):
        from core.transcriber import assign_speakers
        diar = [_DSeg(0, 5, 'SPEAKER_00'), _DSeg(5, 10, 'SPEAKER_01')]
        segs = [
            {'start': 0, 'end': 4, 'text': 'a'},     # 00 と完全に重なる
            {'start': 4, 'end': 9, 'text': 'b'},     # 01 との重なりの方が大きい
            {'start': 20, 'end': 21, 'text': 'c'},   # 重なり無し → 中心が近い 01
        ]
        assert [s['text'] for s in assign_speakers(segs, diar)] == [
            '[SPEAKER_00] a', '[SPEAKER_01] b', '[SPEAKER_01] c']


class TestWriteWav:
    def test_roundtrip(self, tmp_path):
        import wave
        import numpy as np
        from core.transcriber import write_wav_16k
        path = str(tmp_path / 'x.wav')
        write_wav_16k(path, np.array([0.0, 0.5, -0.5, 2.0], dtype=np.float32))
        with wave.open(path) as w:
            assert (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()) == (1, 2, 16000, 4)
            data = np.frombuffer(w.readframes(4), dtype=np.int16)
        assert list(data) == [0, 16383, -16383, 32767]   # 範囲外はクリップ


class TestAutoLanguage:
    def test_detected_language_used_for_filename(self, tmp_path, monkeypatch):
        import core.transcriber as mod

        class Info:
            language, language_probability = 'en', 0.98

        class Model:
            def __init__(self):
                self.languages = []

            def transcribe(self, audio, **kwargs):
                self.languages.append(kwargs['language'])
                return iter([_Seg(0, 1, 'hello')]), Info()

        monkeypatch.setattr(mod, 'get_audio_chunks', lambda path, ffmpeg: [
            {'data': [0.0] * 16000, 'start_time': 0.0}, {'data': [0.0] * 16000, 'start_time': 1.0}])
        t = Transcriber.__new__(Transcriber)
        t.model, t.pipeline, t.assistant_model = Model(), None, None
        t._speculative_supported = False
        t.app_dir, t.ffmpeg_path = str(tmp_path), 'ffmpeg'
        assert t.transcribe_file('a.wav', str(tmp_path), ['txt'], lang='auto', enable_replace=False)
        assert os.listdir(tmp_path) == ['a_en.txt']
        # 2つ目のチャンクは1つ目で判定した言語に揃える
        assert t.model.languages == [None, 'en']


class TestAssignSpeakersByWord:
    def test_segment_is_split_where_speaker_changes(self):
        from core.transcriber import assign_speakers
        diar = [_DSeg(0, 3, 'SPEAKER_00'), _DSeg(3, 6, 'SPEAKER_01')]
        seg = {'start': 0, 'end': 6, 'text': 'こんにちは。はい。',
               'words': [(0, 1, 'こんに'), (1, 2.5, 'ちは。'), (3.2, 4, 'は'), (4, 5, 'い。')]}
        out = assign_speakers([seg], diar, postprocess=lambda t: t + '!')
        assert out == [
            {'start': 0, 'end': 2.5, 'text': '[SPEAKER_00] こんにちは。!'},
            {'start': 3.2, 'end': 5, 'text': '[SPEAKER_01] はい。!'},
        ]

    def test_short_speaker_flicker_is_merged(self):
        from core.transcriber import assign_speakers
        # 2.0〜2.3秒だけ別の話者と判定されても、1秒未満なので直前の発言にまとめる
        diar = [_DSeg(0, 2, 'A'), _DSeg(2, 2.3, 'B'), _DSeg(2.3, 4, 'A'), _DSeg(4, 7, 'C')]
        seg = {'start': 0, 'end': 7, 'text': '',
               'words': [(0, 1, 'あ'), (1, 2, 'い'), (2, 2.3, 'う'), (2.3, 4, 'え'), (4, 7, 'お')]}
        out = assign_speakers([seg], diar)
        assert [o['text'] for o in out] == ['[A] あいうえ', '[C] お']
