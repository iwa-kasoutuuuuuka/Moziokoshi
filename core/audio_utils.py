import os
import subprocess

import numpy as np
from utils.logger import logger

SAMPLE_RATE = 16000

def normalize_int16(raw_audio):
    """int16 PCM を [-1, 1) の float32 に変換する（NumPyのベクトル演算で十分高速）。"""
    return raw_audio.astype(np.float32) / 32768.0

def get_audio_duration(file_path, ffmpeg_path="ffmpeg"):
    """使用するffprobeでメディアの長さを取得します"""
    if ffmpeg_path.lower().endswith('ffmpeg.exe'):
        ffprobe_path = ffmpeg_path[:-10] + 'ffprobe.exe'
    elif ffmpeg_path.lower().endswith('ffmpeg'):
        if os.path.isfile(ffmpeg_path):
            ffprobe_path = ffmpeg_path[:-6] + 'ffprobe'
        else:
            ffprobe_path = 'ffprobe'
    else:
        ffprobe_path = 'ffprobe'

    if not os.path.isfile(ffprobe_path):
        ffprobe_path = 'ffprobe'

    cmd = [
        ffprobe_path, 
        "-v", "error", 
        "-show_entries", "format=duration", 
        "-of", "default=noprint_wrappers=1:nokey=1", 
        file_path
    ]
    
    try:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        return float(result.stdout.strip())
    except Exception as e:
        logger.error(f"Failed to get duration: {e}")
        return 0.0

def load_audio_to_numpy(file_path, ffmpeg_path="ffmpeg", sr=16000):
    """
    FFmpegのパイプを利用して、音声をメモリ上のNumPy配列として直接読み込みます。
    ディスクへの一時書き出しが発生しないため高速です。
    """
    cmd = [
        ffmpeg_path,
        "-v", "error",
        "-i", file_path,
        "-f", "s16le", # Signed 16-bit little-endian
        "-acodec", "pcm_s16le",
        "-ar", str(sr),
        "-ac", "1",
        "-" # Output to stdout
    ]
    
    startupinfo = None
    if os.name == 'nt':
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW

    try:
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, startupinfo=startupinfo)
        out, err = process.communicate()
        if process.returncode != 0:
            logger.error(f"FFmpeg failed to decode audio (exit code {process.returncode}): "
                         f"{err.decode('utf-8', 'replace').strip()[-500:]}")
            return None
        return normalize_int16(np.frombuffer(out, dtype=np.int16))
    except Exception as e:
        logger.error(f"Failed to load audio in-memory: {e}")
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

def get_audio_chunks(file_path, ffmpeg_path, chunk_duration_sec=1200):
    """
    メモリ上で音声を分割し、NumPy配列のリストを返します。
    分割位置は各チャンク末尾付近の無音（最も静かな箇所）に合わせます。
    """
    logger.info(f"Loading {file_path} into memory...")
    audio = load_audio_to_numpy(file_path, ffmpeg_path)
    if audio is None:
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
