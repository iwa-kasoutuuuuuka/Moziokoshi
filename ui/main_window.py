import os
import gc
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QLabel, QFileDialog, QGroupBox, QRadioButton, QCheckBox,
    QTextEdit, QProgressBar, QLineEdit, QButtonGroup, QMessageBox, QTabWidget, QComboBox
)
from PySide6.QtCore import QThread, Signal, QSettings
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from core.transcriber import Transcriber, TranscriptionCancelled, get_gpu_info, is_speculative_supported, load_backend
from core.downloader import get_app_dir
from utils.logger import logger, gui_log_signal

class BackendPreloader(QThread):
    """faster-whisper (CTranslate2) の読み込みには数秒かかるため、画面表示後にバックグラウンドで済ませておく。"""
    ready_signal = Signal(bool, str)  # 推論支援に対応しているか, エラーメッセージ

    def run(self):
        try:
            load_backend()
            self.ready_signal.emit(is_speculative_supported(), "")
        except Exception as e:
            logger.error(f"Failed to load transcription backend: {e}", exc_info=True)
            self.ready_signal.emit(False, str(e))


class TranscriptionThread(QThread):
    progress_signal = Signal(int)
    log_signal = Signal(str)
    segment_signal = Signal(str) # 文字起こし済みセグメント(リアルタイム表示用)
    finished_signal = Signal(bool, str) # success, message

    def __init__(self, files, output_dir, mode, formats, options, transcriber=None):
        super().__init__()
        # 前回の実行で読み込んだモデルを再利用する（None なら run() 内で新規に読み込む）
        self.transcriber = transcriber
        self.files = files
        self.output_dir = output_dir
        self.mode = mode
        self.formats = formats
        self.options = options
        self.enable_speculative = options.get('enable_speculative', True)
        self.is_running = True
        self.was_cancelled = False

    def run(self):
        try:
            app_dir = get_app_dir()
            models_dir = os.path.join(app_dir, 'models')
            
            if self.transcriber is None:
                self.log_signal.emit("Transcriber initialization...")
                self.transcriber = Transcriber(self.mode, models_dir, app_dir, enable_speculative=self.enable_speculative)
            else:
                self.log_signal.emit("Reusing loaded model.")
            transcriber = self.transcriber

            total_files = len(self.files)
            failed_files = []
            for idx, file_path in enumerate(self.files):
                if not self.is_running:
                    self.log_signal.emit("Process cancelled.")
                    self.was_cancelled = True
                    break

                self.log_signal.emit(f"Processing ({idx+1}/{total_files}): {os.path.basename(file_path)}")
                self.segment_signal.emit(f"\n=== {os.path.basename(file_path)} ===")
                self.progress_signal.emit(0) # Reset progress for new file
                
                def progress_cb(pct):
                    if self.is_running:
                        self.progress_signal.emit(pct)
                        
                try:
                    success = transcriber.transcribe_file(
                        file_path=file_path,
                        output_dir=self.output_dir,
                        formats=self.formats,
                        lang=self.options['lang'],
                        enable_filler=self.options['enable_filler'],
                        enable_punc=self.options['enable_punc'],
                        enable_replace=self.options['enable_replace'],
                        enable_diarization=self.options['enable_diarization'],
                        progress_callback=progress_cb,
                        segment_callback=self.segment_signal.emit,
                        cancel_check=lambda: not self.is_running,
                        num_speakers=self.options.get('num_speakers')
                    )
                except TranscriptionCancelled:
                    self.log_signal.emit(f"Cancelled: {os.path.basename(file_path)}")
                    self.was_cancelled = True
                    break
                
                if success:
                    self.progress_signal.emit(100)
                    self.log_signal.emit(f"Completed: {os.path.basename(file_path)}")
                else:
                    failed_files.append(os.path.basename(file_path))
                    self.log_signal.emit(f"Failed: {os.path.basename(file_path)}")

            # キャンセル時も必ず完了通知を出す（出さないとUIのボタンが無効のままになる）
            if self.was_cancelled or not self.is_running:
                self.was_cancelled = True
                self.finished_signal.emit(False, "処理を中止しました。")
            elif failed_files:
                self.finished_signal.emit(False, "失敗したファイル:\n" + "\n".join(failed_files))
            else:
                self.finished_signal.emit(True, "All files processed successfully.")
                
        except Exception as e:
            logger.error(f"Thread error: {e}", exc_info=True)
            self.finished_signal.emit(False, str(e))
            
    def stop(self):
        self.is_running = False

class DropLineEdit(QLineEdit):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setReadOnly(True)
        
    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.accept()
        else:
            event.ignore()
            
    def dropEvent(self, event: QDropEvent):
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if os.path.isdir(path):
                self.setText(path)
            elif os.path.isfile(path):
                self.setText(os.path.dirname(path))

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MoziOkoshi Pro - 音声・動画文字起こし")
        self.setMinimumSize(800, 600)
        self.setAcceptDrops(True)
        
        self.files_to_process = []
        self.worker_thread = None
        # 読み込み済みモデルのキャッシュ。(モード, 推論支援) が同じなら次回の実行で再利用する
        self._transcriber = None
        self._transcriber_key = None
        self.settings = QSettings("MoziOkoshi", "MoziOkoshi Pro")

        self.init_ui()
        self.setup_signals()
        self.load_settings()
        self.check_system()

        self.preloader = BackendPreloader(self)
        self.preloader.ready_signal.connect(self.on_backend_ready)
        self.preloader.start()

    def init_ui(self):
        central_widget = QWidget()
        main_layout = QVBoxLayout(central_widget)
        
        # 1. Input Section
        input_group = QGroupBox("入力ファイル (ドラッグ＆ドロップ可)")
        input_layout = QVBoxLayout()
        self.file_label = QLabel("ファイルが選択されていません")
        self.file_label.setWordWrap(True)
        
        btn_layout = QHBoxLayout()
        self.btn_select_files = QPushButton("ファイルを選択")
        self.btn_select_files.clicked.connect(self.select_files)
        # self.btn_select_folder = QPushButton("フォルダを選択")
        btn_layout.addWidget(self.btn_select_files)
        btn_layout.addStretch()
        
        input_layout.addWidget(self.file_label)
        input_layout.addLayout(btn_layout)
        input_group.setLayout(input_layout)
        main_layout.addWidget(input_group)
        
        # 2. Output Section
        output_group = QGroupBox("出力設定")
        output_layout = QVBoxLayout()
        
        out_dir_layout = QHBoxLayout()
        out_dir_layout.addWidget(QLabel("出力先:"))
        self.out_dir_edit = DropLineEdit()
        self.out_dir_edit.setPlaceholderText("ドラッグ＆ドロップまたはボタンで選択")
        self.btn_out_dir = QPushButton("参照")
        self.btn_out_dir.clicked.connect(self.select_out_dir)
        out_dir_layout.addWidget(self.out_dir_edit)
        out_dir_layout.addWidget(self.btn_out_dir)
        
        format_layout = QHBoxLayout()
        format_layout.addWidget(QLabel("形式:"))
        self.chk_txt = QCheckBox("TXT (全文)")
        self.chk_srt = QCheckBox("SRT (字幕)")
        self.chk_vtt = QCheckBox("VTT (字幕)")
        self.chk_time_txt = QCheckBox("TXT (タイムスタンプ付)")
        self.chk_txt.setChecked(True)
        self.chk_srt.setChecked(True)
        format_layout.addWidget(self.chk_txt)
        format_layout.addWidget(self.chk_srt)
        format_layout.addWidget(self.chk_vtt)
        format_layout.addWidget(self.chk_time_txt)
        format_layout.addStretch()
        
        lang_layout = QHBoxLayout()
        lang_layout.addWidget(QLabel("言語:"))
        self.rdo_ja = QRadioButton("日本語")
        self.rdo_en = QRadioButton("英語")
        self.rdo_auto = QRadioButton("自動判定")
        self.rdo_auto.setToolTip("音声の言語を自動で判定します（出力ファイル名には判定した言語コードが付きます）。")
        self.rdo_ja.setChecked(True)
        lang_layout.addWidget(self.rdo_ja)
        lang_layout.addWidget(self.rdo_en)
        lang_layout.addWidget(self.rdo_auto)
        lang_layout.addStretch()
        
        opt_layout = QHBoxLayout()
        self.chk_filler = QCheckBox("フィラー除去 (えー、あのー 等)")
        self.chk_punc = QCheckBox("句読点補正")
        self.chk_replace = QCheckBox("カスタム置換 (replacement_dict.txt)")
        self.chk_speculative = QCheckBox("推論支援 (Speculative Decoding) - 高速化")
        self.chk_diarization = QCheckBox("話者分離 (発言者の識別)")
        self.chk_replace.setChecked(True)
        self.chk_speculative.setChecked(True)
        self.chk_speculative.setToolTip("Assistantモデル(tiny)を使用して、largeモデルの推論を高速化します。")
        self.chk_diarization.setToolTip("発言者が複数人いる場合に、発言者を [SPEAKER_xx] として識別して文字起こし結果に付与します（ローカルのWeSpeakerモデルを使用するため、処理時間が多少延びます）。")
        opt_layout.addWidget(self.chk_filler)
        opt_layout.addWidget(self.chk_punc)
        opt_layout.addWidget(self.chk_replace)
        opt_layout.addWidget(self.chk_speculative)
        opt_layout.addWidget(self.chk_diarization)
        # 話者数（話者分離ON時のみ有効）。分かっている場合は固定した方が精度が上がる
        self.cmb_speakers = QComboBox()
        self.cmb_speakers.addItem("話者数: 自動", None)
        for n in range(2, 11):
            self.cmb_speakers.addItem(f"話者数: {n}人", n)
        self.cmb_speakers.setToolTip("話者分離で識別する人数。分かっている場合は指定すると精度が上がります。")
        self.cmb_speakers.setEnabled(False)
        self.chk_diarization.toggled.connect(self.cmb_speakers.setEnabled)
        opt_layout.addWidget(self.cmb_speakers)
        opt_layout.addStretch()
        
        output_layout.addLayout(out_dir_layout)
        output_layout.addLayout(format_layout)
        output_layout.addLayout(lang_layout)
        output_layout.addLayout(opt_layout)
        output_group.setLayout(output_layout)
        main_layout.addWidget(output_group)
        
        # 3. Model / GPU Section
        model_group = QGroupBox("処理モード / リソース")
        model_layout = QVBoxLayout()
        
        self.lbl_gpu = QLabel("GPUチェック中...")
        self.lbl_gpu.setStyleSheet("font-weight: bold; color: #e67e22;")
        
        mode_btn_layout = QHBoxLayout()
        self.mode_group = QButtonGroup(self)
        self.rdo_turbo = QRadioButton("Turbo (large-v3-turbo) - 推奨")
        self.rdo_high = QRadioButton("高精度 (large-v3)")
        self.rdo_light = QRadioButton("軽量 (medium)")
        self.rdo_turbo.setChecked(True)
        
        self.mode_group.addButton(self.rdo_turbo, 0)
        self.mode_group.addButton(self.rdo_high, 1)
        self.mode_group.addButton(self.rdo_light, 2)
        
        mode_btn_layout.addWidget(self.rdo_turbo)
        mode_btn_layout.addWidget(self.rdo_high)
        mode_btn_layout.addWidget(self.rdo_light)
        
        model_layout.addWidget(self.lbl_gpu)
        model_layout.addLayout(mode_btn_layout)
        model_group.setLayout(model_layout)
        main_layout.addWidget(model_group)
        
        # 4. Execution & Logs
        exec_layout = QHBoxLayout()
        self.btn_exec = QPushButton("文字起こし開始")
        self.btn_exec.setMinimumHeight(40)
        self.btn_exec.clicked.connect(self.start_processing)
        exec_layout.addWidget(self.btn_exec)

        self.btn_cancel = QPushButton("中止")
        self.btn_cancel.setMinimumHeight(40)
        self.btn_cancel.setToolTip("処理を中止します。処理中のファイルの結果は保存されません（完了済みのファイルは保存済みです）。")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel_processing)
        exec_layout.addWidget(self.btn_cancel)

        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)

        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)

        # 文字起こし結果のリアルタイムプレビュー
        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)

        self.output_tabs = QTabWidget()
        self.output_tabs.addTab(self.log_text, "ログ")
        self.output_tabs.addTab(self.result_text, "文字起こし結果")

        main_layout.addLayout(exec_layout)
        main_layout.addWidget(self.progress_bar)
        main_layout.addWidget(self.output_tabs)
        
        self.setCentralWidget(central_widget)

    def setup_signals(self):
        gui_log_signal.log_msg.connect(self.append_log)

    def _setting_widgets(self):
        """保存対象のチェックボックス / ラジオボタン（QSettings のキー → ウィジェット）。"""
        return {
            'format/txt': self.chk_txt, 'format/srt': self.chk_srt,
            'format/vtt': self.chk_vtt, 'format/timestamp_txt': self.chk_time_txt,
            'lang/ja': self.rdo_ja, 'lang/en': self.rdo_en, 'lang/auto': self.rdo_auto,
            'option/filler': self.chk_filler, 'option/punc': self.chk_punc,
            'option/replace': self.chk_replace, 'option/speculative': self.chk_speculative,
            'option/diarization': self.chk_diarization,
            'mode/turbo': self.rdo_turbo, 'mode/high': self.rdo_high, 'mode/light': self.rdo_light,
        }

    def load_settings(self):
        """前回終了時の出力先・形式・言語・オプション・モードを復元する（未保存の項目は初期値のまま）。"""
        try:
            out_dir = self.settings.value('out_dir', '', type=str)
            if out_dir and os.path.isdir(out_dir):
                self.out_dir_edit.setText(out_dir)
            for key, widget in self._setting_widgets().items():
                if self.settings.contains(key):
                    widget.setChecked(self.settings.value(key, False, type=bool))
            idx = self.settings.value('option/num_speakers_index', 0, type=int)
            if 0 <= idx < self.cmb_speakers.count():
                self.cmb_speakers.setCurrentIndex(idx)
        except Exception as e:
            logger.warning(f"Failed to load settings: {e}")

    def save_settings(self):
        try:
            self.settings.setValue('out_dir', self.out_dir_edit.text())
            for key, widget in self._setting_widgets().items():
                self.settings.setValue(key, widget.isChecked())
            self.settings.setValue('option/num_speakers_index', self.cmb_speakers.currentIndex())
            self.settings.sync()
        except Exception as e:
            logger.warning(f"Failed to save settings: {e}")

    def check_system(self):
        # 1. GPU Check
        use_gpu, vram, force_medium = get_gpu_info()
        text = "リソース状況: "
        if use_gpu:
            text += f"GPU使用可能 (VRAM: {vram:.1f}GB)"
            if force_medium:
                text += " - VRAM不足のため軽量モードに制限されます"
                self.rdo_light.setChecked(True)
                self.rdo_turbo.setEnabled(False)
                self.rdo_high.setEnabled(False)
        else:
            text += "CPU使用中 (GPUが見つからないかCUDAが利用できません)"
            
        self.lbl_gpu.setText(text)

        logger.info("System check completed.")

    def on_backend_ready(self, speculative_supported, error):
        if error:
            self.append_log(f"文字起こしエンジンの読み込みに失敗しました: {error}")
            return
        logger.info("Transcription backend loaded.")
        # 推論支援は faster-whisper 側が assistant_model に対応している場合のみ選択可能にする
        if not speculative_supported:
            self.chk_speculative.setChecked(False)
            self.chk_speculative.setEnabled(False)
            self.chk_speculative.setToolTip("インストールされている faster-whisper が推論支援 (assistant_model) に未対応のため使用できません。")

    def append_log(self, msg):
        self.log_text.append(msg)
        # Scroll to bottom
        scrollbar = self.log_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def append_result(self, text):
        self.result_text.append(text)
        scrollbar = self.result_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def cancel_processing(self):
        if self.worker_thread and self.worker_thread.isRunning():
            self.worker_thread.stop()
            self.btn_cancel.setEnabled(False)
            self.btn_cancel.setText("中止中...")
            logger.info("Cancel requested. Stopping...")

    def select_files(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "ファイルを選択", "", 
            "Media Files (*.mp4 *.mkv *.avi *.wav *.mp3 *.m4a);;All Files (*)"
        )
        if files:
            self.add_files(files)

    def select_out_dir(self):
        dir_path = QFileDialog.getExistingDirectory(self, "出力先フォルダを選択")
        if dir_path:
            self.out_dir_edit.setText(dir_path)

    def add_files(self, files):
        # Extend valid media checking
        valid_exts = ['.mp4', '.mkv', '.avi', '.wav', '.mp3', '.m4a']
        added = []
        for f in files:
            if os.path.splitext(f)[1].lower() in valid_exts:
                if f not in self.files_to_process:
                    self.files_to_process.append(f)
                    added.append(os.path.basename(f))
                    
        if added:
            self.file_label.setText(f"{len(self.files_to_process)}個のファイルが選択されています:\n" + "\n".join([os.path.basename(f) for f in self.files_to_process]))
            # Set default out_dir if empty
            if not self.out_dir_edit.text() and self.files_to_process:
                self.out_dir_edit.setText(os.path.dirname(self.files_to_process[0]))

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.accept()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent):
        urls = event.mimeData().urls()
        files = []
        for url in urls:
            path = url.toLocalFile()
            if os.path.isfile(path):
                files.append(path)
            elif os.path.isdir(path):
                # Optionally scan folder for media
                for root, dirs, fnames in os.walk(path):
                    for fname in fnames:
                        files.append(os.path.join(root, fname))
        if files:
            self.add_files(files)

    def get_selected_mode(self):
        if self.rdo_turbo.isChecked(): return 'large-v3-turbo'
        if self.rdo_high.isChecked(): return 'large-v3'
        if self.rdo_light.isChecked(): return 'medium'
        return 'large-v3-turbo'

    def get_formats(self):
        formats = []
        if self.chk_txt.isChecked(): formats.append('txt')
        if self.chk_srt.isChecked(): formats.append('srt')
        if self.chk_vtt.isChecked(): formats.append('vtt')
        if self.chk_time_txt.isChecked(): formats.append('timestamp_txt')
        return formats

    def start_processing(self):
        if not self.files_to_process:
            QMessageBox.warning(self, "エラー", "入力ファイルが選択されていません。")
            return
            
        out_dir = self.out_dir_edit.text()
        if not out_dir or not os.path.isdir(out_dir):
            QMessageBox.warning(self, "エラー", "有効な出力先フォルダを指定してください。")
            return
            
        formats = self.get_formats()
        if not formats:
            QMessageBox.warning(self, "エラー", "出力形式を少なくとも1つ選択してください。")
            return

        self.btn_exec.setEnabled(False)
        self.btn_exec.setText("処理中...")
        self.btn_cancel.setEnabled(True)
        self.btn_cancel.setText("中止")
        self.result_text.clear()
        self.progress_bar.setValue(0)

        self.save_settings()

        mode = self.get_selected_mode()
        opts = {
            'lang': 'auto' if self.rdo_auto.isChecked() else ('en' if self.rdo_en.isChecked() else 'ja'),
            'enable_filler': self.chk_filler.isChecked(),
            'enable_punc': self.chk_punc.isChecked(),
            'enable_replace': self.chk_replace.isChecked(),
            'enable_speculative': self.chk_speculative.isChecked(),
            'enable_diarization': self.chk_diarization.isChecked(),
            'num_speakers': self.cmb_speakers.currentData()
        }
        
        # モード等が前回と同じなら読み込み済みモデルを再利用する。違う場合は先に解放してVRAMを空ける
        key = (mode, opts['enable_speculative'])
        if self._transcriber_key != key:
            self._transcriber = None
            self._transcriber_key = key
            gc.collect()

        # 処理中にファイルが追加されてもワーカー側のリストが変化しないようコピーを渡す
        self.worker_thread = TranscriptionThread(list(self.files_to_process), out_dir, mode, formats, opts,
                                                 transcriber=self._transcriber)
        self.worker_thread.progress_signal.connect(self.progress_bar.setValue)
        self.worker_thread.log_signal.connect(lambda m: logger.info(m))
        self.worker_thread.segment_signal.connect(self.append_result)
        self.worker_thread.finished_signal.connect(self.on_processing_finished)
        self.worker_thread.start()

    def on_processing_finished(self, success, msg):
        self.btn_exec.setEnabled(True)
        self.btn_exec.setText("文字起こし開始")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.setText("中止")
        cancelled = bool(self.worker_thread and self.worker_thread.was_cancelled)
        # 失敗時に100%表示にならないよう、成功時のみ100%にする
        self.progress_bar.setValue(100 if success else 0)
        if self.worker_thread is not None:
            # 読み込んだモデルを次回の実行で再利用できるよう保持する
            self._transcriber = self.worker_thread.transcriber

        if cancelled:
            QMessageBox.information(self, "中止", "処理を中止しました。完了済みのファイルの結果は出力先に保存されています。")
        elif success:
            QMessageBox.information(self, "完了", "すべての処理が完了しました！")
            # Clear inputs
            self.files_to_process = []
            self.file_label.setText("ファイルが選択されていません")
            self.progress_bar.setValue(0)
        else:
            QMessageBox.warning(self, "エラー終了", f"処理が一部失敗またはキャンセルされました。\n{msg}")

    def closeEvent(self, event):
        self.save_settings()
        # 読み込み途中のスレッドを破棄すると異常終了するため、完了を待つ
        if self.preloader.isRunning():
            self.preloader.wait()
        if self.worker_thread and self.worker_thread.isRunning():
            reply = QMessageBox.question(
                self, '確認', '処理中ですが終了しますか？',
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No
            )
            if reply == QMessageBox.Yes:
                self.worker_thread.stop()
                self.worker_thread.wait()
                event.accept()
            else:
                event.ignore()
        else:
            event.accept()
