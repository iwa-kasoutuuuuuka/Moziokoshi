import os
import sys
import gc

# Windows環境で nvidia-cublas-cu12 などの pip パッケージから DLL を読み込むための設定
if sys.platform == "win32":
    import site
    site_packages_dirs = site.getsitepackages()
    if hasattr(site, 'getusersitepackages'):
        try:
            site_packages_dirs.append(site.getusersitepackages())
        except Exception:
            pass
            
    for sp_dir in site_packages_dirs:
        nvidia_dir = os.path.join(sp_dir, "nvidia")
        if os.path.exists(nvidia_dir):
            for sub in os.listdir(nvidia_dir):
                bin_dir = os.path.join(nvidia_dir, sub, "bin")
                if os.path.exists(bin_dir):
                    try:
                        os.add_dll_directory(bin_dir)
                    except Exception:
                        pass
                    # PATH環境変数にも追加してC++レイヤーからの探索を補助
                    os.environ["PATH"] = bin_dir + os.pathsep + os.environ["PATH"]

    # DLLの明示的なプリロードを実行してctranslate2が確実にロードできるようにする
    import ctypes
    for dll_name in ["cublasLt64_12.dll", "cublas64_12.dll", "nvrtc64_120_0.dll"]:
        try:
            ctypes.CDLL(dll_name)
        except Exception:
            pass

from numba import njit
# import torch  <-- Remove this to save ~2GB in build
from faster_whisper import WhisperModel
from core.audio_utils import get_audio_chunks, cleanup_chunks
from core.text_processor import process_text, load_filler_dict, load_replacement_dict
from utils.logger import logger

def get_gpu_info():
    """
    Returns (use_gpu: bool, vram_gb: float, forced_medium: bool)
    torch を使わずに、環境変数や ctranslate2 の挙動から推測または簡易チェックします。
    """
    # 簡易的に NVIDIA GPU があるかチェック (Windows)
    try:
        import subprocess
        # nvidia-smi が実行できれば GPU ありと判断
        # windowed exe でコンソールが一瞬表示されるのを防ぎ、ドライバ異常時のハングも防止する
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
        res = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                              timeout=10, creationflags=creationflags)
        if res.returncode == 0:
            vram_mb = float(res.stdout.strip().split('\n')[0])
            vram_gb = vram_mb / 1024.0
            forced_medium = vram_gb < 3.0
            return True, vram_gb, forced_medium
    except Exception:
        pass
        
    return False, 0.0, False

@njit(fastmath=True)
def _format_time_numba(seconds):
    """
    時間計算をマシンコードで行う内部関数。
    """
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    if ms >= 1000: # Rounding overflow
        ms = 0
        s += 1
        if s >= 60:
            s = 0
            m += 1
            if m >= 60:
                m = 0
                h += 1
    return h, m, s, ms

def format_timestamp(seconds: float, separator: str = ","):
    """
    Numbaで高速化された時間計算を利用した整形。
    """
    h, m, s, ms = _format_time_numba(seconds)
    return f"{h:02d}:{m:02d}:{s:02d}{separator}{ms:03d}"

def calc_progress(processed_sec, total_sec):
    """処理済み秒数から進捗(0-99%)を返す。100%は全処理(話者分離・出力)完了後に呼び出し側が設定する。"""
    if total_sec <= 0:
        return 0
    return max(0, min(99, int(processed_sec / total_sec * 100)))

def is_speculative_supported():
    """インストール済みの faster-whisper が transcribe(assistant_model=...) に対応しているか。"""
    try:
        import inspect
        return 'assistant_model' in inspect.signature(WhisperModel.transcribe).parameters
    except Exception:
        return False

class TranscriptionCancelled(Exception):
    """ユーザー操作により文字起こしが中止されたことを示す。"""

class Transcriber:
    def __init__(self, mode, model_dir, app_dir, ffmpeg_path, enable_speculative=True):
        self.mode = mode # 'large-v3-turbo', 'large-v3', 'medium'
        self.model_dir = model_dir
        self.app_dir = app_dir
        self.ffmpeg_path = ffmpeg_path
        self.enable_speculative = enable_speculative
        
        # Check GPU
        self.use_gpu, self.vram_gb, self.forced_medium = get_gpu_info()
        self.is_high_end_gpu = self.use_gpu and self.vram_gb >= 12.0
        logger.info(f"GPU Available: {self.use_gpu}, VRAM: {self.vram_gb:.2f}GB (High-end: {self.is_high_end_gpu})")
        
        if self.forced_medium and self.mode != 'medium':
            logger.warning("VRAM is less than 3GB. Forcing 'medium' model.")
            self.mode = 'medium'
            
        # Ensure model is downloaded if not local
        # ローカルフォルダ形式 (models/<mode>/model.bin) を優先。開発環境に残る HFキャッシュも許容する。
        # HFキャッシュのフォルダ名は "models--Systran--faster-whisper-medium" や
        # "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo" のように大文字を含むため、大小文字を無視して判定する
        model_path = os.path.join(self.model_dir, self.mode)
        mode_lower = self.mode.lower()
        has_local = os.path.isfile(os.path.join(model_path, "model.bin"))
        has_hf_cache = os.path.exists(self.model_dir) and any(
            d.lower().endswith(f"--faster-whisper-{mode_lower}") for d in os.listdir(self.model_dir)
        )
        if not has_local and not has_hf_cache:
            from core.downloader import setup_model
            logger.info(f"Model {self.mode} not found locally. Downloading...")
            setup_model(self.mode)
            
        device = "cuda" if self.use_gpu else "cpu"
        
        # CPUではfloat16が使用不可のためint8を使用
        if not self.use_gpu:
            compute_type = "int8"
        elif self.is_high_end_gpu:
            compute_type = "bfloat16"
        else:
            compute_type = "float16"
            
        logger.info(f"Loading model {self.mode} on {device} with {compute_type}...")
        try:
            self.model = WhisperModel(self._resolve_model(self.mode), device=device, compute_type=compute_type, download_root=self.model_dir)
            # CUDA初期化の遅延エラーを事前検出するため、軽量なエンコードテストを実行
            if device == "cuda":
                import numpy as np
                test_audio = np.zeros(16000, dtype=np.float32)  # 1秒の無音
                try:
                    _ = list(self.model.transcribe(test_audio, language="ja")[0])
                except RuntimeError as cuda_err:
                    raise RuntimeError(str(cuda_err))
        except (RuntimeError, ValueError) as e:
            if self.use_gpu:
                if compute_type == "bfloat16":
                    logger.warning(
                        f"bfloat16での初期化に失敗しました ({e})。通常の float16 で再試行します。"
                    )
                    compute_type = "float16"
                    try:
                        self.model = WhisperModel(self._resolve_model(self.mode), device=device, compute_type=compute_type, download_root=self.model_dir)
                        if device == "cuda":
                            import numpy as np
                            test_audio = np.zeros(16000, dtype=np.float32)
                            _ = list(self.model.transcribe(test_audio, language="ja")[0])
                        e = None # 成功したためエラーをクリア
                    except (RuntimeError, ValueError) as err:
                        e = err # 再試行も失敗した場合はエラーを上書きしてフォールバックへ

                if e is not None:
                    logger.warning(
                        f"CUDA初期化に失敗しました ({e})。CPUモード (int8) にフォールバックします。"
                    )
                    self.use_gpu = False
                    self.is_high_end_gpu = False
                    device = "cpu"
                    compute_type = "int8"
                    self.model = WhisperModel(self._resolve_model(self.mode), device=device, compute_type=compute_type, download_root=self.model_dir)
            else:
                raise
                
        # BatchedInferencePipeline の初期化 (ハイエンドGPU環境かつGPUモード時のみ)
        self.pipeline = None
        if self.is_high_end_gpu and self.use_gpu:
            try:
                from faster_whisper import BatchedInferencePipeline
                logger.info("Initializing BatchedInferencePipeline for high-end GPU...")
                self.pipeline = BatchedInferencePipeline(self.model)
            except Exception as e:
                logger.warning(f"Failed to initialize BatchedInferencePipeline: {e}. Falling back to standard pipeline.")
        
        # Speculative Decoding用アシスタントモデル (largeモデル使用時のみ)
        # faster-whisper のバージョンによって transcribe() が assistant_model を
        # サポートしているか確認し、未対応ならスキップする
        self.assistant_model = None
        self._speculative_supported = False
        if self.enable_speculative and 'large' in self.mode:
            if is_speculative_supported():
                logger.info("Loading assistant model (tiny) for speculative decoding...")
                self.assistant_model = WhisperModel(self._resolve_model("tiny"), device=device, compute_type=compute_type, download_root=self.model_dir)
                self._speculative_supported = True
            else:
                logger.warning(
                    f"Speculative decoding is not supported in faster-whisper {self._get_fw_version()}. "
                    "Skipping assistant model to save VRAM. Upgrade faster-whisper to enable this feature."
                )
            
        # .wespeaker モデルの自動コピー処理（完全オフラインポータブル用）
        try:
            local_wespeaker_dir = os.path.join(self.model_dir, "wespeaker", "en")
            local_wespeaker_model = os.path.join(local_wespeaker_dir, "model.onnx")
            if os.path.exists(local_wespeaker_model):
                from pathlib import Path
                import shutil
                target_wespeaker_dir = os.path.join(Path.home(), ".wespeaker", "en")
                target_wespeaker_model = os.path.join(target_wespeaker_dir, "model.onnx")
                if not os.path.exists(target_wespeaker_model):
                    os.makedirs(target_wespeaker_dir, exist_ok=True)
                    logger.info(f"Copying bundled WeSpeaker model to user directory: {target_wespeaker_model}")
                    shutil.copy2(local_wespeaker_model, target_wespeaker_model)
        except Exception as e:
            logger.warning(f"Failed to auto-configure WeSpeaker model directory: {e}")
            
        logger.info("Models loaded successfully.")

    def _resolve_model(self, name):
        """models/<name>/model.bin があればそのローカルパスを返し、無ければモデル名を返す。
        ローカルパス指定ならHFキャッシュ不要・ネットワーク確認なしで完全オフラインに読み込める。"""
        local_dir = os.path.join(self.model_dir, name)
        if os.path.isfile(os.path.join(local_dir, "model.bin")):
            return local_dir
        return name

    @staticmethod
    def _get_fw_version():
        """faster-whisper のバージョン文字列を取得する。"""
        try:
            import faster_whisper
            return getattr(faster_whisper, '__version__', 'unknown')
        except Exception:
            return 'unknown'

    def transcribe_file(self, file_path, output_dir, formats, lang='ja', enable_filler=False, enable_punc=False, 
                       enable_replace=True, enable_diarization=False, progress_callback=None, segment_callback=None,
                       cancel_check=None):
        """cancel_check が True を返すと TranscriptionCancelled を送出して中断する（結果は出力しない）。"""
        logger.info(f"Starting transcription for: {file_path}")
        if self.assistant_model and self._speculative_supported:
            logger.info("Speculative decoding is ENABLED.")
        
        chunks = get_audio_chunks(file_path, self.ffmpeg_path)
        if not chunks:
            logger.error("No valid audio found in the file.")
            return False
        
        # 辞書をファイル単位で1回だけ読み込む（セグメントごとの再読み込みを回避）
        fillers = load_filler_dict(self.app_dir) if enable_filler else None
        rep_dict = load_replacement_dict(self.app_dir) if enable_replace else None
            
        all_segments = []
        total_chunks = len(chunks)
        total_sec = sum(len(c['data']) for c in chunks) / 16000.0  # 16kHzモノラル
        last_pct = -1
        
        try:
            for i, chunk in enumerate(chunks):
                chunk_data = chunk['data']
                time_offset = chunk['start_time']
                
                logger.info(f"Processing chunk {i+1}/{total_chunks}...")
                
                # トランスクライブ実行（1回のみ）
                if self.pipeline:
                    transcribe_kwargs = {
                        "language": lang,
                        "beam_size": 5,
                        "condition_on_previous_text": False,
                        "vad_filter": True,  # 仕様: 無音区間でのハルシネーション防止のためVADを標準で有効化
                        "vad_parameters": dict(min_silence_duration_ms=500),
                        "batch_size": 16
                    }
                    segments, info = self.pipeline.transcribe(chunk_data, **transcribe_kwargs)
                else:
                    transcribe_kwargs = {
                        "language": lang,
                        "beam_size": 5,
                        "condition_on_previous_text": False,
                        "vad_filter": True,  # 仕様: 無音区間でのハルシネーション防止のためVADを標準で有効化
                        "vad_parameters": dict(min_silence_duration_ms=500)
                    }
                    if self.assistant_model and self._speculative_supported:
                        transcribe_kwargs["assistant_model"] = self.assistant_model
                    segments, info = self.model.transcribe(chunk_data, **transcribe_kwargs)
                
                for segment in segments:
                    # segments はジェネレータなので、ここで抜ければ以降の推論は実行されない
                    if cancel_check and cancel_check():
                        raise TranscriptionCancelled()

                    # テキスト後処理（事前読み込み済みの辞書を使用）
                    text = process_text(
                        segment.text, self.app_dir,
                        enable_filler_removal=enable_filler,
                        enable_punctuation=enable_punc,
                        enable_replacement=enable_replace,
                        fillers=fillers,
                        replacement_dict=rep_dict
                    )
                    
                    adjusted_segment = {
                        "start": segment.start + time_offset,
                        "end": segment.end + time_offset,
                        "text": text
                    }
                    all_segments.append(adjusted_segment)
                    
                    if segment_callback:
                        segment_callback(text)
                    
                    # セグメントの終了時刻から進捗を算出（値が変わったときだけ通知）
                    if progress_callback:
                        pct = calc_progress(adjusted_segment["end"], total_sec)
                        if pct != last_pct:
                            last_pct = pct
                            progress_callback(pct)
                    
                # メモリ解放
                gc.collect()
                    
            if cancel_check and cancel_check():
                raise TranscriptionCancelled()

            # 話者分離が有効な場合
            if enable_diarization:
                tmp_wav = None
                try:
                    logger.info("Running Speaker Diarization...")
                    import subprocess
                    import tempfile
                    from diarize import diarize

                    # 一時WAVファイルを作成してFFmpegで抽出
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                        tmp_wav = tmp.name

                    # 16kHz モノラルのWAV形式で音声を抽出
                    cmd = [
                        self.ffmpeg_path,
                        "-y", "-v", "quiet",
                        "-i", file_path,
                        "-ar", "16000",
                        "-ac", "1",
                        tmp_wav
                    ]
                    
                    startupinfo = None
                    if os.name == 'nt':
                        startupinfo = subprocess.STARTUPINFO()
                        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                        
                    subprocess.run(cmd, startupinfo=startupinfo, check=True)

                    # 話者分離を実行
                    diarization_result = diarize(tmp_wav)
                    diarization_segments = diarization_result.segments

                    # 各文字起こしセグメントと話者分離セグメントを時間ベースでアライメント
                    if diarization_segments:
                        logger.info("Aligning speaker labels with transcription segments...")
                        aligned_segments = []
                        for t_seg in all_segments:
                            t_start = t_seg['start']
                            t_end = t_seg['end']
                            
                            best_speaker = "UNKNOWN"
                            max_overlap = 0.0
                            
                            for d_seg in diarization_segments:
                                overlap_start = max(t_start, d_seg.start)
                                overlap_end = min(t_end, d_seg.end)
                                overlap = max(0.0, overlap_end - overlap_start)
                                
                                if overlap > max_overlap:
                                    max_overlap = overlap
                                    best_speaker = d_seg.speaker
                                    
                            if max_overlap == 0.0 and len(diarization_segments) > 0:
                                t_mid = (t_start + t_end) / 2.0
                                closest_seg = min(diarization_segments, key=lambda s: abs(((s.start + s.end) / 2.0) - t_mid))
                                best_speaker = closest_seg.speaker
                                
                            # 話者ラベルをテキストの先頭に付与
                            aligned_segments.append({
                                "start": t_start,
                                "end": t_end,
                                "text": f"[{best_speaker}] {t_seg['text']}"
                            })
                        all_segments = aligned_segments
                        logger.info("Speaker alignment completed.")
                    else:
                        logger.warning("No speakers detected during diarization. Skipping alignment.")
                except Exception as diarize_err:
                    logger.error(f"Speaker Diarization failed: {diarize_err}", exc_info=True)
                finally:
                    # 一時ファイルを削除 (FFmpegや話者分離が失敗した場合も残さない)
                    if tmp_wav:
                        try:
                            os.unlink(tmp_wav)
                        except Exception:
                            pass

            # 結果をエクスポート
            self._export_results(file_path, output_dir, formats, lang, all_segments)
            logger.info(f"Completed transcription for: {file_path}")
            return True
            
        finally:
            cleanup_chunks(chunks)
            gc.collect()

    def _export_results(self, file_path, output_dir, formats, lang, segments):
        base_name = os.path.splitext(os.path.basename(file_path))[0]
        suffix = f"_{lang}"
        
        if "txt" in formats:
            out_path = os.path.join(output_dir, f"{base_name}{suffix}.txt")
            with open(out_path, "w", encoding="utf-8") as f:
                for seg in segments:
                    f.write(f"{seg['text'].strip()}\n")
            logger.info(f"Saved: {out_path}")
            
        if "srt" in formats:
            out_path = os.path.join(output_dir, f"{base_name}{suffix}.srt")
            with open(out_path, "w", encoding="utf-8") as f:
                for idx, seg in enumerate(segments, start=1):
                    start = format_timestamp(seg['start'], ",")
                    end = format_timestamp(seg['end'], ",")
                    f.write(f"{idx}\n{start} --> {end}\n{seg['text'].strip()}\n\n")
            logger.info(f"Saved: {out_path}")
            
        if "vtt" in formats:
            out_path = os.path.join(output_dir, f"{base_name}{suffix}.vtt")
            with open(out_path, "w", encoding="utf-8") as f:
                f.write("WEBVTT\n\n")
                for seg in segments:
                    start = format_timestamp(seg['start'], ".")
                    end = format_timestamp(seg['end'], ".")
                    f.write(f"{start} --> {end}\n{seg['text'].strip()}\n\n")
            logger.info(f"Saved: {out_path}")
            
        if "timestamp_txt" in formats:
            out_path = os.path.join(output_dir, f"{base_name}{suffix}_timestamp.txt")
            with open(out_path, "w", encoding="utf-8") as f:
                for seg in segments:
                    start = format_timestamp(seg['start'], ".")[:8] # HH:MM:SS
                    f.write(f"[{start}] {seg['text'].strip()}\n")
            logger.info(f"Saved: {out_path}")
