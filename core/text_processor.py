import os
import re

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

from numba import njit
import numpy as np


@njit(cache=True)
def _numba_trie_match(text_chars, trie_data, trie_is_end):
    """
    NumbaでJITコンパイルされたTrie木マッチング・エンジン。
    C言語のポインタ遷移と同等の速度で動作します。
    """
    n = len(text_chars)
    result_mask = np.ones(n, dtype=np.bool_)
    
    i = 0
    while i < n:
        state = 0
        curr_i = i
        temp_match_len = 0
        
        while curr_i < n:
            char_code = text_chars[curr_i]
            # シンプルな文字コードマッチング（ハッシュ計算なしのO(1)アクセス）
            # trie_dataは [state, char_code] -> next_state の2D配列
            if char_code < 0 or char_code >= trie_data.shape[1]: # 簡易的な制限
                break
            
            next_state = trie_data[state, char_code]
            if next_state == 0:
                break
            
            state = next_state
            curr_i += 1
            if trie_is_end[state]:
                temp_match_len = curr_i - i
        
        if temp_match_len > 0:
            for k in range(i, i + temp_match_len):
                result_mask[k] = False
            i += temp_match_len
        else:
            i += 1
            
    return result_mask

def remove_fillers(text, fillers):
    if not fillers or not text:
        return text
    
    # 1. Build Array-based Trie (Pythonで構築し、Numbaへ渡す)
    # 文字を Unicode ポイントに変換
    all_chars = sorted(list(set("".join(fillers))))
    char_map = {c: ord(c) for c in all_chars}
    max_char = max(char_map.values()) if char_map else 0
    
    # 最大文字コードが大きすぎる場合はフォールバック
    if max_char > 65535:
        # 以前のトライ木実装（Python）を使用
        return _remove_fillers_python(text, fillers)
        
    # [状態数, 文字コード範囲] の遷移テーブル
    # 簡易的に状態数を計算
    total_states = sum(len(f) for f in fillers) + 1
    trie_data = np.zeros((total_states, max_char + 1), dtype=np.int32)
    trie_is_end = np.zeros(total_states, dtype=np.bool_)
    
    next_free_state = 1
    for filler in fillers:
        state = 0
        for char in filler:
            c_code = ord(char)
            if trie_data[state, c_code] == 0:
                trie_data[state, c_code] = next_free_state
                next_free_state += 1
            state = trie_data[state, c_code]
        trie_is_end[state] = True
        
    # 2. Match with Numba
    text_arr = np.array([ord(c) for c in text], dtype=np.int32)
    mask = _numba_trie_match(text_arr, trie_data, trie_is_end)
    
    # 3. Reconstruct string
    result = []
    for i, m in enumerate(mask):
        if m:
            result.append(text[i])
            
    return _cleanup_after_removal("".join(result))

def _remove_fillers_python(text, fillers):
    # フォールバック用（以前のトライ木実装）
    trie = {}
    for filler in fillers:
        node = trie
        for char in filler:
            node = node.setdefault(char, {})
        node[_END] = True
    result = []
    i = 0
    n = len(text)
    while i < n:
        node = trie
        curr_i = i
        temp_match_len = 0
        while curr_i < n and text[curr_i] in node:
            node = node[text[curr_i]]
            curr_i += 1
            if _END in node:
                temp_match_len = curr_i - i
        if temp_match_len > 0:
            i += temp_match_len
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
        
    # フィラー除去と同じTrieロジックを使用するが、マッチした際に置換を行う
    # 簡略化のため、ここでは最長一致置換を実装
    # (より高速にするには _numba_trie_match を拡張して ID を返すようにするが、
    #  一般的な辞書サイズであれば Python での Trie 走査でも十分高速)
    
    fillers = list(replacement_dict.keys())
    # 最長一致のために長い順にソート
    fillers.sort(key=len, reverse=True)
    
    trie = {}
    for filler in fillers:
        node = trie
        for char in filler:
            node = node.setdefault(char, {})
        node[_END] = replacement_dict[filler]
        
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
