import pytest

from src.translit import skeleton, transliterate


def test_ascii_passes_through_unchanged():
    assert transliterate("acme pvt ltd") == "acme pvt ltd"
    assert transliterate("") == "" and transliterate(None) == ""


@pytest.mark.parametrize("native,latin", [
    ("प्राइवेट लिमिटेड", "private limited"),        # Devanagari
    ("శివా సర్వీసెస్", "shiva services"),              # Telugu
    ("ಮಾಡರ್ನ್", "modern"),                              # Kannada
    ("শিবা", "shiva"),                                   # Bengali
    ("ਲਿਮਿਟੇਡ", "limited"),                            # Gurmukhi
    ("ലിമിറ്റഡ്", "limited"),                           # Malayalam
    ("லிமிடெட்", "limited"),                            # Tamil
    ("લિમિટેડ", "limited"),                             # Gujarati
])
def test_every_indic_script_skeletonizes_like_its_english_source(native, latin):
    assert skeleton(native) == skeleton(latin)


def test_mixed_script_keeps_latin_words():
    assert skeleton("स्टार tech लिमिटेड") == skeleton("star tech limited")


def test_native_digits_become_ascii():
    assert transliterate("१२३") == "123"


def test_skeleton_absorbs_vowel_and_aspiration_noise():
    assert skeleton("Techn0logies") != ""          # digits survive as characters
    assert skeleton("bhandari") == skeleton("pandari")
    assert skeleton("infra") == "infr"
