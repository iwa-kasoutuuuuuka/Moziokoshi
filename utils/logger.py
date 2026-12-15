import os
import sys
import logging
from logging.handlers import RotatingFileHandler
from PySide6.QtCore import QObject, Signal

def get_app_dir():
    if getattr(sys, 'frozen', False):
        return os.path.dirname(sys.executable)
    else:
        return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

class LogSignal(QObject):
    log_msg = Signal(str)

class GUILogHandler(logging.Handler):
    def __init__(self, log_signal):
        super().__init__()
        self.log_signal = log_signal

    def emit(self, record):
        msg = self.format(record)
        self.log_signal.log_msg.emit(msg)

# Global signal instance
gui_log_signal = LogSignal()

LOG_MAX_BYTES = 5 * 1024 * 1024  # 5MB を超えたら log.txt.1 ... にローテーション
LOG_BACKUP_COUNT = 3

def _open_log_file_handler():
    """log.txt 用のハンドラを作る。
    MOZIOKOSHI_LOG_DIR 環境変数で出力先を変更でき（テスト等）、空文字ならファイル出力しない。
    アプリフォルダに書き込めない場合は %LOCALAPPDATA%\\MoziOkoshi に出力し、それも無理ならファイル出力を諦める
    （ログが書けないだけで起動できなくなるのを防ぐ）。"""
    override = os.environ.get('MOZIOKOSHI_LOG_DIR')
    if override is not None:
        candidates = [override] if override else []
    else:
        candidates = [get_app_dir()]
        local_appdata = os.environ.get('LOCALAPPDATA')
        if local_appdata:
            candidates.append(os.path.join(local_appdata, 'MoziOkoshi'))
    for log_dir in candidates:
        try:
            os.makedirs(log_dir, exist_ok=True)
            return RotatingFileHandler(os.path.join(log_dir, 'log.txt'), maxBytes=LOG_MAX_BYTES,
                                       backupCount=LOG_BACKUP_COUNT, encoding='utf-8')
        except OSError:
            continue
    return None

def setup_logger():
    logger = logging.getLogger('MoziOkoshi')
    logger.setLevel(logging.DEBUG)

    if logger.handlers:
        logger.handlers.clear()

    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

    # File handler
    fh = _open_log_file_handler()
    if fh is not None:
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    # GUI Handler
    gh = GUILogHandler(gui_log_signal)
    gh.setLevel(logging.INFO)
    gh.setFormatter(formatter)
    logger.addHandler(gh)
    
    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.DEBUG)
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    
    return logger

logger = setup_logger()
