# MoziOkoshi Pro 仕様書 (v1.3.0)

## 概要
MoziOkoshi Proは、OpenAI Whisper (Faster-Whisper) をベースにした、究極のパフォーマンスと実用性を追求した音声・動画文字起こしアプリケーションです。

## 技術的特徴 (Pro Edition)

### 1. 推論の高速化
- **バッチ推論**: VRAM 12GB以上ではバッチサイズ16、8GB以上ではバッチサイズ8の `BatchedInferencePipeline` を使用します。
- **Speculative Decoding**: `tiny` モデルをアシスタントにする機能ですが、faster-whisper 1.2.1 は `assistant_model` に未対応のため、現在は無効です（対応版がインストールされている場合のみ有効化されます）。
- **モデルの再利用**: 同じモード・設定で続けて実行する場合は、読み込み済みのモデルを再利用します。

### 2. 音声・テキスト処理
- **分割**: 約20分ごとに分割し、分割位置は直前30秒内で最も静かな箇所に合わせます。
- **テキスト処理**: Trie 木による最長一致で置換・フィラー除去を行います。Trie 木は辞書ごとにキャッシュします。

### 3. ディスク I/O の排除 (In-Memory Processing)
PyAV（FFmpeg ライブラリの Python バインディング。faster-whisper の依存）で、音声データを一時ファイルとして書き出すことなく 16kHz モノラルの NumPy 配列としてメモリへロードします。外部の `ffmpeg.exe` は使用しません。これにより、SSD/HDD の負荷を軽減し、全体的なレイテンシを最小化しています。
話者分離ライブラリはファイル入力のみ対応のため、話者分離を有効にした場合だけ、読み込み済みの音声を一時WAVに書き出して渡します（処理後に削除）。

### 4. ビルドの軽量化
PyInstaller のビルドプロセスを独自に最適化。
- **不要モジュールの除外**: OpenCV, Matplotlib, Pandas 等の不要なライブラリを除外。SciPy と Scikit-learn は話者分離が使用するため同梱します。
- **torch の除外**: 話者分離ライブラリ diarize は torch を使いますが、発話検出（faster-whisper 同梱の ONNX 版 Silero VAD）と話者特徴量（NumPy 実装の Kaldi 互換 fbank + WeSpeaker ONNX）を `core/diarization.py` で置き換えているため、torch / torchaudio は同梱しません。
- **起動の高速化**: faster-whisper / CTranslate2 の読み込みは画面表示後にバックグラウンドで行います。
- **資産の選択的コピー**: Hugging Face の巨大なキャッシュフォルダ（`.cache`）をコピーせず、実行に必要な実体ファイルのみを同梱。
- **最終サイズ**: 15GB から 約6.2GB への削減に成功。

## ファイル構造
```
MoziOkoshi/
├── core/                 # コアロジック (文字起こし・音声処理・テキスト処理)
├── ui/                   # GUI (PySide6 / カスタムQSS)
├── utils/                # ユーティリティ (ロギング等)
├── models/               # 必要なモデルデータ (large-v3-turbo, medium, tiny, wespeaker)
├── replacement_dict.txt  # カスタム置換辞書
└── filler_dict.txt       # フィラー除去辞書
```

## パフォーマンス指標
- **処理速度**: large-v3-turbo 使用時、音声実時間の約 1/10 〜 1/5 (NVIDIA RTX 3060 以上環境)
- **メモリ使用量**: 約 3GB 〜 5GB (処理モードに依存)
- **配布形式**: 完全ポータブル版 (実行ファイル + 内部ライブラリ一式)

## セキュリティ
- **100% ローカル処理**: インターネットへの音声データ送信は一切行われません。
- **プライバシー保護**: 入力ファイルや認識結果が外部サーバーに記録されることはありません。