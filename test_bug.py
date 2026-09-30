import os
from core.transcriber import Transcriber
from core.downloader import get_ffmpeg_path

app_dir = os.path.dirname(os.path.abspath(__file__))
ffmpeg_path = get_ffmpeg_path()
models_dir = os.path.join(app_dir, 'models')

transcriber = Transcriber('medium', models_dir, app_dir, ffmpeg_path)

file_path = os.path.join(app_dir, 'test_audio.wav')
output_dir = os.path.join(app_dir, 'test_output_diarization')
os.makedirs(output_dir, exist_ok=True)

print("--- Running Speaker Diarization Transcription Test ---")
try:
    # 話者分離を有効にして文字起こしを実行
    success = transcriber.transcribe_file(
        file_path=file_path,
        output_dir=output_dir,
        formats=['txt', 'srt'],
        lang='ja',
        enable_filler=False,
        enable_punc=False,
        enable_diarization=True
    )
    print("Transcription test with Diarization completed.")
    print("Success status:", success)
    
    # 出力ファイルの中身を確認
    txt_path = os.path.join(output_dir, 'test_audio_ja.txt')
    if os.path.exists(txt_path):
        with open(txt_path, 'r', encoding='utf-8') as f:
            print("Output Text:\n", f.read().strip())
except Exception as e:
    import traceback
    traceback.print_exc()
