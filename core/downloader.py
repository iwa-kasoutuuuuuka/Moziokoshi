import os
import sys
import shutil

def get_app_dir():
    if getattr(sys, 'frozen', False):
        return os.path.dirname(sys.executable)
    else:
        return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def setup_model(model_name="large-v3-turbo"):
    """モデルを models/<model_name>/ にローカルフォルダ形式で直接ダウンロードする。
    Transcriber と build.py はこのフォルダ (model.bin を含む) を直接読み込む。
    HFキャッシュ形式 (models--*) は Windows で本体が重複するため使用しない。"""
    model_dir = os.path.join(get_app_dir(), "models", model_name)
    try:
        from faster_whisper.utils import download_model
        os.makedirs(model_dir, exist_ok=True)

        print(f"Downloading model {model_name} to {model_dir}...")
        download_model(model_name, output_dir=model_dir)
        if not os.path.isfile(os.path.join(model_dir, "model.bin")):
            raise FileNotFoundError(f"model.bin not found in {model_dir}")
        print("Model downloaded successfully.")
        return True
    except Exception as e:
        print(f"Failed to download model: {e}")
        # ダウンロード途中のファイルが残らないよう、model.bin が揃っていないフォルダは削除する
        if not os.path.isfile(os.path.join(model_dir, "model.bin")):
            shutil.rmtree(model_dir, ignore_errors=True)
        return False

if __name__ == "__main__":
    print("Running initial setup...")
    setup_model("large-v3-turbo")
    print("Initial setup complete.")
