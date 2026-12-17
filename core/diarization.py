"""torch を使わない話者分離。

diarize パッケージは発話検出 (silero-vad) と話者特徴量 (wespeakerruntime) で torch / torchaudio を
使うため、配布物が数百MB大きくなり起動も遅くなる。ここでは同じ処理を
  - 発話検出: faster-whisper 同梱の Silero VAD (ONNX)
  - 話者特徴量: Kaldi 互換 fbank (NumPy 実装) + WeSpeaker ResNet34 (ONNX)
で置き換え、クラスタリング以降は diarize の実装をそのまま使う。
"""
import functools
import os
import urllib.request

import numpy as np

from utils.logger import logger

SAMPLE_RATE = 16000
WESPEAKER_URL = ("https://wespeaker-1256283475.cos.ap-shanghai.myqcloud.com/"
                 "models/voxceleb/voxceleb_resnet34_LM.onnx")

# diarize.vad.run_vad の既定値と同じ
VAD_PARAMS = dict(threshold=0.45, min_speech_duration_ms=200, min_silence_duration_ms=50, speech_pad_ms=20)

_FLOAT32_EPS = float(np.finfo(np.float32).eps)


# ---------------------------------------------------------------------------
# Kaldi 互換 fbank（torchaudio.compliance.kaldi.fbank と同じ計算）
# ---------------------------------------------------------------------------

def _mel(freq):
    return 1127.0 * np.log(1.0 + np.asarray(freq, dtype=np.float64) / 700.0)


@functools.lru_cache(maxsize=4)
def _mel_banks(num_bins, padded_len, sr, low_freq=20.0):
    num_fft_bins = padded_len // 2
    nyquist = sr / 2.0
    fft_bin_width = sr / padded_len
    mel_low, mel_high = _mel(low_freq), _mel(nyquist)
    delta = (mel_high - mel_low) / (num_bins + 1)
    b = np.arange(num_bins, dtype=np.float64)[:, None]
    left = mel_low + b * delta
    center = mel_low + (b + 1.0) * delta
    right = mel_low + (b + 2.0) * delta
    mel = _mel(fft_bin_width * np.arange(num_fft_bins, dtype=np.float64))[None, :]
    up = (mel - left) / (center - left)
    down = (right - mel) / (right - center)
    banks = np.maximum(0.0, np.minimum(up, down))
    # ナイキスト周波数のビン分を 0 で埋めて (num_bins, num_fft_bins + 1) にする
    return np.pad(banks, ((0, 0), (0, 1)))


def kaldi_fbank(waveform, sr=SAMPLE_RATE, num_mel_bins=80, frame_length_ms=25, frame_shift_ms=10,
                preemphasis=0.97):
    """Kaldi 形式の log mel fbank を返す (frames, num_mel_bins)。
    wespeakerruntime と同じく hamming 窓・dither なし・エネルギー項なし。
    waveform は int16 相当のスケール (±32768) を想定する。"""
    x = np.asarray(waveform, dtype=np.float64)
    win = int(sr * frame_length_ms / 1000)
    shift = int(sr * frame_shift_ms / 1000)
    if len(x) < win:
        return np.zeros((0, num_mel_bins), dtype=np.float32)
    n_frames = 1 + (len(x) - win) // shift
    frames = np.lib.stride_tricks.as_strided(
        x, shape=(n_frames, win), strides=(x.strides[0] * shift, x.strides[0])).copy()
    frames -= frames.mean(axis=1, keepdims=True)                      # remove_dc_offset
    prev = np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
    frames -= preemphasis * prev                                       # preemphasis
    n = np.arange(win)
    frames *= 0.54 - 0.46 * np.cos(2.0 * np.pi * n / (win - 1))        # hamming (非周期)
    padded = 1 << (win - 1).bit_length()                               # 2のべき乗に切り上げ
    power = np.abs(np.fft.rfft(frames, n=padded, axis=1)) ** 2
    mel_energy = power @ _mel_banks(num_mel_bins, padded, sr).T
    return np.log(np.maximum(mel_energy, _FLOAT32_EPS)).astype(np.float32)


# ---------------------------------------------------------------------------
# WeSpeaker 話者特徴量 (ONNX)
# ---------------------------------------------------------------------------

def find_wespeaker_model(model_dir=None):
    """同梱モデル (models/wespeaker/en/model.onnx) → ユーザーキャッシュ (~/.wespeaker/en) の順に探し、
    無ければユーザーキャッシュにダウンロードする。"""
    candidates = []
    if model_dir:
        candidates.append(os.path.join(model_dir, "wespeaker", "en", "model.onnx"))
    user_model = os.path.join(os.path.expanduser("~"), ".wespeaker", "en", "model.onnx")
    candidates.append(user_model)
    for path in candidates:
        if os.path.isfile(path):
            return path

    logger.info(f"WeSpeaker model not found. Downloading to {user_model} ...")
    os.makedirs(os.path.dirname(user_model), exist_ok=True)
    tmp = user_model + ".part"
    try:
        urllib.request.urlretrieve(WESPEAKER_URL, tmp)
        os.replace(tmp, user_model)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return user_model


class SpeakerEmbedder:
    def __init__(self, onnx_path):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.inter_op_num_threads = 1
        so.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
        self.session = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])

    def embed(self, audio):
        """audio: [-1, 1] の float 配列 (16kHz)。256次元の埋め込みを返す。特徴量が作れなければ None。"""
        feats = kaldi_fbank(np.asarray(audio, dtype=np.float64) * 32768.0)
        if len(feats) == 0:
            return None
        feats = feats - feats.mean(axis=0)  # CMN
        out = self.session.run(output_names=["embs"], input_feed={"feats": feats[None, :, :]})
        return out[0][0]


# ---------------------------------------------------------------------------
# diarize パッケージへの差し込み
# ---------------------------------------------------------------------------

def _read_wav(path):
    import soundfile as sf
    audio, sr = sf.read(str(path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        raise ValueError(f"16kHz の音声を想定しています (sr={sr})")
    return audio


def run_vad(audio_path, **_):
    """diarize.vad.run_vad の置き換え（faster-whisper 同梱の ONNX 版 Silero VAD を使用）。"""
    from diarize.utils import SpeechSegment
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    audio = _read_wav(audio_path)
    stamps = get_speech_timestamps(audio, VadOptions(**VAD_PARAMS), sampling_rate=SAMPLE_RATE)
    segments = [SpeechSegment(start=s["start"] / SAMPLE_RATE, end=s["end"] / SAMPLE_RATE) for s in stamps]
    logger.info(f"VAD complete: {len(segments)} speech segments")
    return segments


def make_extract_embeddings(onnx_path):
    """diarize.embeddings.extract_embeddings の置き換え関数を返す。
    窓の切り方は元実装と同じだが、窓ごとに一時WAVを書き出さずメモリ上で処理する。"""
    def extract_embeddings(audio_path, speech_segments):
        from diarize.embeddings import EMBEDDING_STEP, EMBEDDING_WINDOW, MIN_SEGMENT_DURATION
        from diarize.utils import SubSegment

        embedder = SpeakerEmbedder(onnx_path)
        audio = _read_wav(audio_path)
        embeddings, subsegments = [], []
        for idx, seg in enumerate(speech_segments):
            if seg.duration < MIN_SEGMENT_DURATION:
                continue
            if seg.duration <= EMBEDDING_WINDOW * 1.5:
                windows = [(seg.start, seg.end)]
            else:
                windows = []
                win_start = seg.start
                while win_start + MIN_SEGMENT_DURATION < seg.end:
                    windows.append((win_start, min(win_start + EMBEDDING_WINDOW, seg.end)))
                    win_start += EMBEDDING_STEP
            for win_start, win_end in windows:
                emb = embedder.embed(audio[int(win_start * SAMPLE_RATE):int(win_end * SAMPLE_RATE)])
                if emb is not None:
                    embeddings.append(emb)
                    subsegments.append(SubSegment(start=win_start, end=win_end, parent_idx=idx))
        if not embeddings:
            return np.empty((0, 256), dtype=np.float32), []
        logger.info(f"Extracted {len(embeddings)} speaker embeddings")
        return np.stack(embeddings), subsegments
    return extract_embeddings


def diarize_wav(wav_path, num_speakers=None, model_dir=None):
    """16kHz モノラル WAV を話者分離し、diarize の DiarizeResult を返す。"""
    import importlib
    pkg = importlib.import_module("diarize")
    # diarize() はモジュール内の run_vad / extract_embeddings を参照するので差し替える
    pkg.run_vad = run_vad
    pkg.extract_embeddings = make_extract_embeddings(find_wespeaker_model(model_dir))
    if num_speakers:
        return pkg.diarize(wav_path, num_speakers=num_speakers)
    return pkg.diarize(wav_path)
