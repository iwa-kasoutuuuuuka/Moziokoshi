import os
import re
from functools import lru_cache

# Trie木の終端マーカー。文字列キー('#'等)にすると本文中の同じ文字と衝突するため、専用オブジェクトを使う
_END = object()

def _cleanup_after_removal(text):
    # フィラー除去後に残った連続スペース・連続読点(「、えー、」→「、、」)・先頭の読点を整理する
    text = re.sub(r' +', ' ', text)
    text = re.sub(r'([、，,])\s*[、，,]+', r'\1', text)
    return text.strip().lstrip('、，, ')

def load_filler_dict(app_dir):
    filler_path = os.path.join(app_dir, 'filler_dict.txt')
    fillers = []
    if os.path.exists(filler_path):
        # utf-8-sig: メモ帳等で「UTF-8 (BOM付き)」保存された辞書でも先頭行が壊れないようにする
        with open(filler_path, 'r', encoding='utf-8-sig') as f:
            for line in f:
                word = line.strip()
                if word:
                    fillers.append(word)
    return fillers

# 長音「ー」を含むフィラー(えー、あのー、うーん等)は通常の単語にまず現れないため、どこにあっても除去する。
# 含まないもの(まあ、なんか、ていうか等)は「まあまあ」「そんなんかな」のような単語の一部を誤って
# 消さないよう、文頭・句読点や空白の直後・直前のフィラーの直後にある場合だけ除去する。
_BOUNDARY_CHARS = frozenset('、。，．,.!?！？「」『』（）()…・ 　\t\n')


@lru_cache(maxsize=16)
def _build_trie(pairs):
    """(キー, 値) のタプル列から Trie 木を構築する。同じ辞書なら構築結果を再利用する。"""
    trie = {}
    for key, value in pairs:
        if not key:
            continue
        node = trie
        for char in key:
            node = node.setdefault(char, {})
        node[_END] = value
    return trie


def _filler_allowed(text, start, word, after_removed):
    if 'ー' in word:
        return True
    at_boundary = start == 0 or after_removed or text[start - 1] in _BOUNDARY_CHARS
    # 「まあまあ」のように同じ語が連続する場合は単語とみなして残す
    repeated = text.startswith(word, start + len(word))
    return at_boundary and not repeated


def remove_fillers(text, fillers):
    if not fillers or not text:
        return text

    trie = _build_trie(tuple((f, f) for f in fillers))
    result = []
    i = 0
    n = len(text)
    last_removed_end = -1
    while i < n:
        node = trie
        curr_i = i
        match_len = 0
        # 最長一致: 除去条件を満たす候補のうち最も長いものを採用する
        while curr_i < n and text[curr_i] in node:
            node = node[text[curr_i]]
            curr_i += 1
            if _END in node and _filler_allowed(text, i, node[_END], i == last_removed_end):
                match_len = curr_i - i
        if match_len > 0:
            i += match_len
            last_removed_end = i
        else:
            result.append(text[i])
            i += 1
    return _cleanup_after_removal("".join(result))

def add_punctuation(text):
    if not text:
        return text
        
    text = text.strip()
    # If the text does not end with punctuation, add a period
    # (英語など末尾がASCII文字の場合は '.'、日本語の場合は '。')
    if not text.endswith(('。', '！', '？', '.', '!', '?')):
        # 読点で終わっている場合は「、。」にならないよう読点を句点に置き換える
        text = text.rstrip('、，, ')
        if not text:
            return text
        text += '.' if text[-1].isascii() else '。'
        
    # Optional: simple heuristic for commas.
    # We leave deeper structural commas to the model, but we can fix obvious gaps.
    # A simple approach is just keeping the model's output for internal commas.
    
    return text

def load_replacement_dict(app_dir):
    rep_path = os.path.join(app_dir, 'replacement_dict.txt')
    replacements = {}
    if os.path.exists(rep_path):
        with open(rep_path, 'r', encoding='utf-8-sig') as f:
            for line in f:
                if line.startswith('#') or ',' not in line:
                    continue
                parts = line.strip().split(',')
                # 置換元が空の行(",xxx")は無視する
                if len(parts) >= 2 and parts[0].strip():
                    replacements[parts[0].strip()] = parts[1].strip()
    return replacements

def replace_terms(text, replacement_dict):
    if not replacement_dict or not text:
        return text
        
    # フィラー除去と同じTrie木で最長一致置換を行う
    trie = _build_trie(tuple(replacement_dict.items()))

    result = []
    i = 0
    n = len(text)
    while i < n:
        node = trie
        curr_i = i
        temp_match_len = 0
        replacement_val = ""
        
        while curr_i < n and text[curr_i] in node:
            node = node[text[curr_i]]
            curr_i += 1
            if _END in node:
                temp_match_len = curr_i - i
                replacement_val = node[_END]
        
        if temp_match_len > 0:
            result.append(replacement_val)
            i += temp_match_len
        else:
            result.append(text[i])
            i += 1
            
    return "".join(result)

def process_text(text, app_dir, enable_filler_removal=False, enable_punctuation=False, enable_replacement=True,
                 fillers=None, replacement_dict=None):
    """テキスト後処理を適用する。
    
    fillers / replacement_dict を渡すと辞書ファイルの再読み込みをスキップし、
    事前読み込み済みのオブジェクトを直接使用する（パフォーマンス最適化）。
    """
    processed = text

    # 1. Filler Removal (除去)
    # 置換より先に行う。置換を先にすると「えーっと」が置換辞書の「えー」で部分的に消され、
    # 「っと」だけが残ってフィラー辞書の最長一致が効かなくなるため。
    if enable_filler_removal:
        filler_list = fillers if fillers is not None else load_filler_dict(app_dir)
        processed = remove_fillers(processed, filler_list)

    # 2. Custom Term Replacement (置換)
    if enable_replacement:
        rep_dict = replacement_dict if replacement_dict is not None else load_replacement_dict(app_dir)
        if rep_dict:
            processed = replace_terms(processed, rep_dict)

    # 3. Punctuation (句読点)
    if enable_punctuation:
        processed = add_punctuation(processed)
        
    return processed
