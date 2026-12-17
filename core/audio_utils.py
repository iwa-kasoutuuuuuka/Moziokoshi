import numpy as np
from utils.logger import logger

SAMPLE_RATE = 16000

def load_audio_to_numpy(file_path, sr=SAMPLE_RATE):
    """音声・動画ファイルをデコードし、16kHzモノラルの float32 配列としてメモリ上に読み込む。
    PyAV (faster-whisper に同梱の FFmpeg ライブラリ) を使うため、外部の ffmpeg.exe は不要。"""
    try:
        from faster_whisper.audio import decode_audio
        return decode_audio(file_path, sampling_rate=sr)
    except Exception as e:
        logger.error(f"Failed to decode audio: {e}")
        return None

def find_split_point(audio, target, search_sec=30, frame_sec=0.1, sr=SAMPLE_RATE, lower=0):
    """target(サンプル位置)の手前 search_sec 秒の範囲で最も静かなフレームの中央を返す。
    固定長で切ると単語の途中で分割され、境界付近の誤認識・欠落の原因になるため。
    lower より前（＝前のチャンク）は探索しない。"""
    frame = int(frame_sec * sr)
    lo = max(lower, target - int(search_sec * sr))
    region = audio[lo:target]
    n_frames = len(region) // frame
    if n_frames == 0:
        return target
    frames = region[:n_frames * frame].reshape(n_frames, frame)
    energy = np.mean(frames * frames, axis=1)
    best = int(np.argmin(energy))
    return lo + best * frame + frame // 2

def get_audio_chunks(file_path, chunk_duration_sec=1200):
    """
    メモリ上で音声を分割し、NumPy配列のリストを返します。
    分割位置は各チャンク末尾付近の無音（最も静かな箇所）に合わせます。
    """
    logger.info(f"Loading {file_path} into memory...")
    audio = load_audio_to_numpy(file_path)
    if audio is None or len(audio) == 0:
        return []
    return split_audio(audio, chunk_duration_sec)

def split_audio(audio, chunk_duration_sec=1200, sr=SAMPLE_RATE):
    samples_per_chunk = chunk_duration_sec * sr
    total_samples = len(audio)

    chunks = []
    start = 0
    while start < total_samples:
        end = start + samples_per_chunk
        if end >= total_samples:
            end = total_samples
        else:
            # 極端に短いチャンクができないよう、探索はチャンクの後半に限定する
            end = find_split_point(audio, end, sr=sr, lower=start + samples_per_chunk // 2)
            if end <= start:
                end = start + samples_per_chunk
        chunks.append({
            "data": audio[start:end],
            "start_time": start / sr
        })
        start = end

    logger.info(f"Audio loaded and split into {len(chunks)} in-memory chunks.")
    return chunks

def cleanup_chunks(chunks):
    """メモリ内処理ではディスククリーンアップは不要ですが、明示的に参照を切ります"""
    chunks.clear()
