import pytest
from core.text_processor import (
    add_punctuation, load_filler_dict, load_replacement_dict,
    process_text, remove_fillers, replace_terms,
)

FILLERS = ['えー', 'あのー', 'えーっと', 'まあ', 'なんか']


class TestRemoveFillers:
    def test_removes_simple_filler(self):
        assert remove_fillers('あのー今日は晴れです', FILLERS) == '今日は晴れです'

    def test_longest_match_wins(self):
        # 「えー」より「えーっと」を優先して丸ごと除去する
        assert remove_fillers('えーっと今日は', FILLERS) == '今日は'

    def test_leading_comma_is_stripped(self):
        assert remove_fillers('えーっと、今日は', FILLERS) == '今日は'

    def test_duplicate_commas_are_collapsed(self):
        # 回帰テスト: 文中のフィラーを除去すると「、、」が残っていた
        assert remove_fillers('今日は、えー、晴れです', FILLERS) == '今日は、晴れです'

    def test_no_fillers_returns_text_unchanged(self):
        assert remove_fillers('今日は晴れです', FILLERS) == '今日は晴れです'

    @pytest.mark.parametrize('text', ['', None])
    def test_empty_text(self, text):
        assert remove_fillers(text, FILLERS) == text

    def test_empty_filler_list(self):
        assert remove_fillers('えー今日は', []) == 'えー今日は'

    def test_filler_with_large_codepoint_falls_back(self):
        # BMP外の文字(絵文字)を含む辞書でも例外にならずPython実装で処理される
        assert remove_fillers('😀今日は', ['😀']) == '今日は'

    @pytest.mark.parametrize('text, expected', [
        ('まあまあ良い', 'まあまあ良い'),             # 重ね言葉は単語として残す
        ('そんなんかな', 'そんなんかな'),             # 単語の途中の「なんか」は消さない
        ('まあ、今日は', '今日は'),                   # 文頭のフィラーは消す
        ('今日は、なんか暑い', '今日は、暑い'),       # 読点直後のフィラーは消す
        ('えーまあ今日は', '今日は'),                 # 直前のフィラーを消した位置も文頭扱い
        ('今日はえー晴れ', '今日は晴れ'),             # 長音を含むフィラーは文中でも消す
    ])
    def test_word_boundary_rule(self, text, expected):
        assert remove_fillers(text, FILLERS) == expected

    def test_fallback_handles_hash_in_text(self):
        # 回帰テスト: 終端マーカー'#'が本文の'#'と衝突して TypeError になっていた
        assert remove_fillers('😀#1', ['😀']) == '#1'


class TestAddPunctuation:
    def test_japanese_gets_maru(self):
        assert add_punctuation('今日は晴れです') == '今日は晴れです。'

    def test_english_gets_period(self):
        assert add_punctuation('Hello world') == 'Hello world.'

    @pytest.mark.parametrize('text', ['終わり。', '本当！', '本当？', 'Done.', 'Wow!', 'Really?'])
    def test_existing_punctuation_is_kept(self, text):
        assert add_punctuation(text) == text

    def test_strips_whitespace(self):
        assert add_punctuation('  こんにちは  ') == 'こんにちは。'

    def test_trailing_comma_becomes_period(self):
        assert add_punctuation('今日は晴れ、') == '今日は晴れ。'
        assert add_punctuation('、') == ''

    @pytest.mark.parametrize('text', ['', None])
    def test_empty(self, text):
        assert add_punctuation(text) == text


class TestReplaceTerms:
    def test_basic_replacement(self):
        assert replace_terms('テニスをする', {'テニス': 'Tennis'}) == 'Tennisをする'

    def test_longest_match_preferred(self):
        d = {'文字': 'moji', '文字起こし': 'MoziOkoshi'}
        assert replace_terms('文字起こしと文字', d) == 'MoziOkoshiとmoji'

    def test_replace_with_empty_string(self):
        assert replace_terms('えー今日は', {'えー': ''}) == '今日は'

    def test_hash_after_match_does_not_crash(self):
        # 回帰テスト: 置換語の直後に'#'があると TypeError でスレッドごと落ちていた
        assert replace_terms('テニス#1', {'テニス': 'Tennis'}) == 'Tennis#1'
        assert replace_terms('C#とC', {'C': 'シー'}) == 'シー#とシー'

    def test_empty_dict_or_text(self):
        assert replace_terms('abc', {}) == 'abc'
        assert replace_terms('', {'a': 'b'}) == ''


class TestDictionaryLoading:
    def test_load_replacement_dict(self, tmp_path):
        (tmp_path / 'replacement_dict.txt').write_text(
            '# コメント\n文字起こし, MoziOkoshi \nテニス,Tennis\n区切りなし\n', encoding='utf-8')
        assert load_replacement_dict(str(tmp_path)) == {
            '文字起こし': 'MoziOkoshi', 'テニス': 'Tennis'}

    def test_load_filler_dict_skips_blank_lines(self, tmp_path):
        (tmp_path / 'filler_dict.txt').write_text('えー\n\n  あのー  \n', encoding='utf-8')
        assert load_filler_dict(str(tmp_path)) == ['えー', 'あのー']

    def test_bom_is_ignored(self, tmp_path):
        # 「UTF-8 (BOM付き)」で保存された辞書でも先頭行が有効になる
        (tmp_path / 'filler_dict.txt').write_text('えー\nあのー\n', encoding='utf-8-sig')
        (tmp_path / 'replacement_dict.txt').write_text('テニス,Tennis\n', encoding='utf-8-sig')
        assert load_filler_dict(str(tmp_path)) == ['えー', 'あのー']
        assert load_replacement_dict(str(tmp_path)) == {'テニス': 'Tennis'}

    def test_empty_replacement_key_is_skipped(self, tmp_path):
        (tmp_path / 'replacement_dict.txt').write_text(',x\nテニス,Tennis\n', encoding='utf-8')
        assert load_replacement_dict(str(tmp_path)) == {'テニス': 'Tennis'}

    def test_missing_files_return_empty(self, tmp_path):
        assert load_filler_dict(str(tmp_path)) == []
        assert load_replacement_dict(str(tmp_path)) == {}


class TestProcessText:
    def test_filler_removal_runs_before_replacement(self):
        # 回帰テスト: 置換辞書の「えー」が先に効くと「えーっと」が「っと」になっていた
        out = process_text('えーっと、今日は', '.', enable_filler_removal=True,
                           enable_replacement=True, fillers=FILLERS,
                           replacement_dict={'えー': ''})
        assert out == '今日は'

    def test_all_options(self):
        out = process_text('あのー文字起こしのテスト', '.', enable_filler_removal=True,
                           enable_punctuation=True, enable_replacement=True,
                           fillers=FILLERS, replacement_dict={'文字起こし': 'MoziOkoshi'})
        assert out == 'MoziOkoshiのテスト。'

    def test_all_options_disabled(self):
        assert process_text('えー今日は', '.', enable_replacement=False) == 'えー今日は'

    def test_preloaded_dicts_skip_file_access(self, tmp_path):
        # 辞書を渡した場合は app_dir にファイルが無くても動く
        out = process_text('テニス', str(tmp_path), replacement_dict={'テニス': 'Tennis'})
        assert out == 'Tennis'
