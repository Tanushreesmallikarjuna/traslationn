"""Tests for Step 4 (language identification).

The held-out sentences below were NOT copied into data/langid_corpus, so this
measures generalisation, not memorisation.
"""
import pytest

from src.language_id import (LanguageIdError, detect_by_script, detect_language,
                             evaluate, load_default_model, load_model,
                             read_corpus, save_model, train_model)

HELD_OUT = {
    "kn": [
        "ಶಾಲೆಯ ಮುಂದೆ ದೊಡ್ಡ ಮರ ಇದೆ.",
        "ಅವಳು ತುಂಬಾ ಚೆನ್ನಾಗಿ ಹಾಡುತ್ತಾಳೆ.",
        "ನಾಳೆ ನಮ್ಮ ಪರೀಕ್ಷೆ ಪ್ರಾರಂಭವಾಗುತ್ತದೆ.",
        "ಈ ಹಸ್ತಪ್ರತಿಯನ್ನು ಓಲೆಗರಿಯಲ್ಲಿ ಬರೆಯಲಾಗಿದೆ.",
    ],
    "te": [
        "పాఠశాల ముందు పెద్ద చెట్టు ఉంది.",
        "ఆమె చాలా బాగా పాడుతుంది.",
        "రేపు మా పరీక్ష ప్రారంభమవుతుంది.",
        "ఈ గ్రంథం తాళపత్రంపై రాయబడింది.",
    ],
    "ta": [
        "பள்ளியின் முன் பெரிய மரம் உள்ளது.",
        "அவள் மிகவும் நன்றாகப் பாடுகிறாள்.",
        "நாளை எங்கள் தேர்வு தொடங்குகிறது.",
        "இந்த ஓலைச்சுவடி கையால் எழுதப்பட்டது.",
    ],
}


def test_detects_each_language():
    for code, sentences in HELD_OUT.items():
        for sentence in sentences:
            prediction = detect_language(sentence)
            assert prediction.language == code, f"{sentence} -> {prediction.language}"
            assert prediction.confidence > 0.5
            assert prediction.name in ("Kannada", "Telugu", "Tamil")


def test_high_held_out_accuracy():
    texts, labels = [], []
    for code, sentences in HELD_OUT.items():
        texts.extend(sentences)
        labels.extend([code] * len(sentences))
    report = evaluate(texts, labels)
    assert report["accuracy"] >= 0.9
    assert report["n"] == 12
    assert len(report["confusion_matrix"]) == 3


def test_probabilities_are_a_distribution():
    prediction = detect_language("ಇದು ಒಂದು ಹಳೆಯ ಹಸ್ತಪ್ರತಿ.")
    assert sum(prediction.probabilities.values()) == pytest.approx(1.0, abs=0.01)
    assert prediction.language in prediction.probabilities
    assert set(prediction.probabilities) == {"kn", "te", "ta"}


def test_english_is_rejected_not_guessed():
    prediction = detect_language("This manuscript describes an ancient temple.")
    assert prediction.language == "unknown"
    assert prediction.confidence == 0.0
    assert prediction.warnings


def test_empty_text_is_unknown():
    prediction = detect_language("   ")
    assert prediction.language == "unknown"
    assert prediction.warnings


def test_noisy_ocr_text_still_detected():
    noisy = "## ಇದು ಒಂದು ಹಳೆಯ ### ಹಸ್ತಪ್ರತಿ... @@@ ನಮಸ್ಕಾರ ~~~"
    prediction = detect_language(noisy)
    assert prediction.language == "kn"


def test_short_text_warns():
    prediction = detect_language("ಮಳೆ")
    assert prediction.language == "kn"
    assert any("Very short" in w for w in prediction.warnings)


def test_script_baseline_agrees():
    text = "இது ஒரு பழைய ஓலைச்சுவடி."
    assert detect_by_script(text).language == "ta"
    assert detect_language(text).baseline == "ta"


def test_mixed_script_warns():
    # roughly equal amounts of Kannada and Tamil: no single language should win confidently
    mixed = "ಇದು ಒಂದು ಪುಸ್ತಕ இது ஒரு புத்தகம் நமஸ்காரம் நமஸ್ಕಾರ"
    prediction = detect_language(mixed)
    assert prediction.warnings
    assert any("Mixed scripts" in w for w in prediction.warnings)
    assert prediction.confidence < 0.9


def test_corpus_loading_and_training():
    corpus = read_corpus()
    assert set(corpus) == {"kn", "te", "ta"}
    assert all(len(lines) >= 10 for lines in corpus.values())
    model = train_model(corpus)
    assert list(model.classes_) == ["kn", "ta", "te"]


def test_save_and_load_model(tmp_path):
    model = load_default_model()
    path = save_model(model, tmp_path / "langid.pkl")
    reloaded = load_model(path)
    text = "ಇದು ಒಂದು ಪುಸ್ತಕ."
    assert reloaded.predict([text])[0] == model.predict([text])[0]


def test_missing_corpus_raises(tmp_path):
    with pytest.raises(LanguageIdError):
        read_corpus(tmp_path)
