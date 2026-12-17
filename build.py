import os
import sys
import subprocess
import shutil

def build():
    print("Starting optimized build process for MoziOkoshi Pro...")
    app_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Ensure models exist first
    models_dir = os.path.join(app_dir, 'models')
    filler_dict = os.path.join(app_dir, 'filler_dict.txt')
    
    # Ensure necessary models are present
    from core.downloader import setup_model
    def has_model(name):
        # 同梱対象はローカルフォルダ形式 (models/<name>/model.bin) のみ
        return os.path.isfile(os.path.join(models_dir, name, 'model.bin'))

    # large-v3-turbo: 標準 / medium: VRAM 3GB未満で強制選択 / tiny: Speculative Decoding用
    for name in ['large-v3-turbo', 'medium', 'tiny']:
        if not has_model(name):
            print(f"Model {name} not found. Downloading...")
            setup_model(name)
        
    # Ensure WeSpeaker model is present (話者分離用。models/wespeaker/en/model.onnx として同梱する)
    try:
        from core.diarization import find_wespeaker_model
        wespeaker_model = find_wespeaker_model(models_dir)
    except Exception as e:
        wespeaker_model = None
        print(f"Warning: Failed to prepare WeSpeaker model: {e}")
        
    # Pyinstaller command
    # We explicitly exclude heavy libraries to keep the build size small.
    # 注意: sklearn / scipy は話者分離 (diarize.clustering) が import するため除外しないこと。
    # 除外するとEXE版で話者分離が ModuleNotFoundError になり、話者タグが付かなくなる。
    # torch / torchaudio は diarize の依存として入るが、発話検出と話者特徴量は core/diarization.py で
    # ONNX 実装に置き換えているため実行時には不要。同梱すると数百MB増え、起動も遅くなるので除外する。
    # 音声のデコードは PyAV (faster-whisper の依存) で行うため ffmpeg.exe も同梱しない。
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm",
        "--windowed",
        "--name", "MoziOkoshi",
        "--icon", "app_icon.ico",
        "--add-data", f"{filler_dict};.",
        "--add-data", "replacement_dict.txt;.",
        "--add-data", "app_icon.png;.",
        "--add-data", "ui/styles.qss;ui/",
        "--collect-data", "faster_whisper",
        "--collect-data", "ctranslate2",
        "--collect-all", "diarize",
        "--hidden-import", "onnxruntime",
        "--hidden-import", "soundfile",
        "--exclude-module", "torch",
        "--exclude-module", "torchaudio",
        "--exclude-module", "torchvision",
        "--exclude-module", "silero_vad",
        "--exclude-module", "wespeakerruntime",
        "--exclude-module", "kaldiio",
        "--exclude-module", "matplotlib",
        "--exclude-module", "cv2",
        "--exclude-module", "pandas",
        "--exclude-module", "spacy",
        "--exclude-module", "paddle",
        "--exclude-module", "nltk",
        "main.py"
    ]
    
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    
    # Post build step: Selective copying of assets
    dist_dir = os.path.join(app_dir, 'dist', 'MoziOkoshi')
    
    # 1. 以前のビルドで同梱していた FFmpeg を削除（PyAV でデコードするため不要）
    old_ffmpeg = os.path.join(dist_dir, 'ffmpeg')
    if os.path.exists(old_ffmpeg):
        shutil.rmtree(old_ffmpeg)
            
    # 2. Selective Copy Models (only actual model files, no HF cache)
    if os.path.exists(models_dir):
        print("Copying models (selective)...")
        dest_models = os.path.join(dist_dir, 'models')
        if not os.path.exists(dest_models):
            os.makedirs(dest_models)
        
        # ローカルモデルフォルダ(models/<name>/model.bin)のみコピーする。
        # Transcriber はこのフォルダを直接読み込むため HFキャッシュ(models--*)は不要。
        # (HFキャッシュはWindowsでは blobs と snapshots に本体が重複しサイズが倍になる)
        # medium は VRAM 3GB未満の環境で強制選択されるため同梱する。
        for name in ['large-v3-turbo', 'medium', 'tiny']:
            src = os.path.join(models_dir, name)
            if not os.path.isfile(os.path.join(src, 'model.bin')):
                print(f"Warning: models/{name} not found. This model will require a download at runtime.")
                continue
            dst = os.path.join(dest_models, name)
            if os.path.exists(dst):
                shutil.rmtree(dst)
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns('.cache', '.locks'))

        # 以前のビルドで同梱されていたHFキャッシュを削除
        for d in os.listdir(dest_models):
            if d.startswith('models--'):
                shutil.rmtree(os.path.join(dest_models, d))

        # Copy WeSpeaker model (for offline diarization)
        if wespeaker_model:
            print("Copying WeSpeaker model...")
            dest_wespeaker = os.path.join(dest_models, "wespeaker", "en")
            os.makedirs(dest_wespeaker, exist_ok=True)
            dst = os.path.join(dest_wespeaker, "model.onnx")
            if os.path.abspath(wespeaker_model) != os.path.abspath(dst):
                shutil.copy2(wespeaker_model, dst)
                    
    # 3. Copy specifications document
    spec_file = os.path.join(app_dir, '仕様書.md')
    if os.path.exists(spec_file):
        print("Copying 仕様書.md...")
        shutil.copy2(spec_file, os.path.join(dist_dir, '仕様書.md'))
            
    # 4. Copy CUDA DLLs (cublas, nvrtc) for offline GPU acceleration
    print("Copying CUDA DLLs...")
    try:
        import site
        site_packages_dirs = site.getsitepackages()
        if hasattr(site, 'getusersitepackages'):
            try:
                site_packages_dirs.append(site.getusersitepackages())
            except Exception:
                pass
                
        copied_dlls = 0
        dest_internal = os.path.join(dist_dir, '_internal')
        if os.path.exists(dest_internal):
            for sp_dir in site_packages_dirs:
                nvidia_dir = os.path.join(sp_dir, "nvidia")
                if os.path.exists(nvidia_dir):
                    for sub in os.listdir(nvidia_dir):
                        bin_dir = os.path.join(nvidia_dir, sub, "bin")
                        if os.path.exists(bin_dir):
                            for f in os.listdir(bin_dir):
                                if f.endswith('.dll') and ('cublas' in f or 'nvrtc' in f):
                                    src_dll = os.path.join(bin_dir, f)
                                    dst_dll = os.path.join(dest_internal, f)
                                    print(f"Copying {f} to _internal...")
                                    shutil.copy2(src_dll, dst_dll)
                                    copied_dlls += 1
            print(f"Copied {copied_dlls} CUDA DLLs successfully.")
        else:
            print("Warning: _internal directory not found. Skipping CUDA DLL copy.")
    except Exception as e:
        print(f"Warning: Failed to copy CUDA DLLs: {e}")

    print("\nBuild finished successfully!")
    print(f"Check the distribution folder: {dist_dir}")
    print("")

if __name__ == "__main__":
    build()
