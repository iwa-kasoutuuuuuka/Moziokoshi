import numpy as np
from core.audio_utils import find_split_point, normalize_int16, split_audio

SR = 16000


def test_normalize_int16():
    out = normalize_int16(np.array([0, 16384, -32768], dtype=np.int16))
    assert out.dtype == np.float32
    assert list(out) == [0.0, 0.5, -1.0]


def test_split_point_moves_to_silence():
    # 0〜60秒の音声で、40〜41秒だけ無音。60秒地点の手前30秒から最も静かな位置を探す
    audio = np.full(60 * SR, 0.5, dtype=np.float32)
    audio[40 * SR:41 * SR] = 0.0
    point = find_split_point(audio, 60 * SR)
    assert 40 * SR <= point < 41 * SR


def test_split_audio_covers_everything_without_overlap():
    audio = np.random.default_rng(0).uniform(-1, 1, 250 * SR).astype(np.float32)
    audio[95 * SR:96 * SR] = 0.0            # 1つ目の境界(100秒)の手前に無音
    chunks = split_audio(audio, chunk_duration_sec=100)
    assert sum(len(c['data']) for c in chunks) == len(audio)
    assert 95 <= chunks[1]['start_time'] < 96
    starts = [c['start_time'] for c in chunks]
    assert starts == sorted(starts)


def test_split_audio_short_input_is_one_chunk():
    chunks = split_audio(np.zeros(5 * SR, dtype=np.float32), chunk_duration_sec=100)
    assert len(chunks) == 1 and chunks[0]['start_time'] == 0.0


def test_split_audio_empty():
    assert split_audio(np.zeros(0, dtype=np.float32)) == []


def test_split_point_does_not_search_previous_chunk():
    # 前のチャンク(0〜10秒)に無音があっても、lower より前は選ばない
    audio = np.full(30 * SR, 0.5, dtype=np.float32)
    audio[2 * SR:3 * SR] = 0.0
    point = find_split_point(audio, 20 * SR, lower=10 * SR)
    assert 10 * SR <= point <= 20 * SR


def test_chunks_are_at_least_half_length():
    # 各チャンク先頭が無音でも、短いチャンクが量産されない
    audio = np.full(100 * SR, 0.5, dtype=np.float32)
    for sec in range(0, 100, 10):
        audio[sec * SR:sec * SR + SR // 2] = 0.0
    chunks = split_audio(audio, chunk_duration_sec=10)
    assert all(len(c['data']) >= 5 * SR for c in chunks[:-1])
    assert len(chunks) <= 20
