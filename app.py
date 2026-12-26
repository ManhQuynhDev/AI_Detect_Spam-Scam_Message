import json
import os
import mimetypes
import re
import sys
import shutil
import tempfile
import threading
from email import policy
from email.parser import BytesParser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR
sys.path.insert(0, str(BASE_DIR / "Multinomial_Naive_Bayes"))
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(PROJECT_DIR))

from predict_mnb import (
    HAM_KEYWORD_GROUPS,
    SPAM_KEYWORD_GROUPS,
    find_keyword_indicators,
    load_model,
    predict_message,
)
from text_normalization import normalize_vietnamese_text
from model_postprocessing import apply_risk_override, ensure_spam_evidence


model, vectorizer, threshold, positive_label = load_model()
phobert_state = None
phobert_lock = threading.Lock()
phobert_mlp_state = None
phobert_mlp_lock = threading.Lock()
linear_svm_state = None
linear_svm_lock = threading.Lock()
logistic_regression_state = None
logistic_regression_lock = threading.Lock()
random_forest_state = None
random_forest_artifact_signature = None
random_forest_lock = threading.Lock()
tfidf_mlp_state = None
tfidf_mlp_lock = threading.Lock()
cnn_1d_state = None
cnn_1d_lock = threading.Lock()
lstm_state = None
lstm_lock = threading.Lock()
bilstm_state = None
bilstm_lock = threading.Lock()


def load_phobert_state():
    global phobert_state

    with phobert_lock:
        if phobert_state is None:
            from Phobert.predict_phobert import (
                get_word_tokenizer,
                load_model as load_phobert_model,
                predict_message as predict_phobert_message,
            )

            model_dir = PROJECT_DIR / "Phobert" / "output" / "phobert_spam_scam"
            loaded_model = load_phobert_model(model_dir)
            phobert_state = (
                loaded_model,
                get_word_tokenizer(model_dir),
                predict_phobert_message,
            )

    return phobert_state


def predict_with_phobert(message):
    loaded, word_tokenize, predict_phobert_message = load_phobert_state()
    phobert_model, tokenizer, threshold, positive_label, max_length, device = loaded
    result = predict_phobert_message(
        message,
        phobert_model,
        tokenizer,
        threshold,
        positive_label,
        max_length,
        device,
        word_tokenize,
    )
    return add_keyword_evidence(result, message)


def load_phobert_mlp_state():
    global phobert_mlp_state

    with phobert_mlp_lock:
        if phobert_mlp_state is None:
            from Phobert_MLP.perdict_train_phobert_with_mlp import (
                load_model as load_phobert_mlp_model,
                predict_message as predict_phobert_mlp_message,
            )

            model_dir = PROJECT_DIR / "output" / "phobert_mlp"
            loaded_model = load_phobert_mlp_model(model_dir)
            phobert_mlp_state = (
                loaded_model,
                predict_phobert_mlp_message,
            )

    return phobert_mlp_state


def predict_with_phobert_mlp(message):
    loaded, predict_phobert_mlp_message = load_phobert_mlp_state()
    (
        mlp_model,
        tokenizer,
        threshold,
        positive_label,
        max_length,
        device,
        word_tokenize,
    ) = loaded
    result = predict_phobert_mlp_message(
        message,
        mlp_model,
        tokenizer,
        threshold,
        positive_label,
        max_length,
        device,
        word_tokenize,
    )
    return add_keyword_evidence(result, message)


def load_linear_svm_state():
    global linear_svm_state

    with linear_svm_lock:
        if linear_svm_state is None:
            from Linear_SVM.Linear_support_vector_machine import (
                load_decision_threshold,
                load_trained_model,
                predict_message as predict_linear_svm_message,
            )

            linear_svm_state = (
                load_trained_model(),
                load_decision_threshold(),
                predict_linear_svm_message,
            )

    return linear_svm_state


def predict_with_linear_svm(message):
    (
        trained_model,
        decision_threshold,
        predict_linear_svm_message,
    ) = load_linear_svm_state()
    result = predict_linear_svm_message(
        message,
        trained_model,
        decision_threshold,
    )
    result["evidence_sufficient"] = True
    return add_keyword_evidence(result, message)


def load_logistic_regression_state():
    global logistic_regression_state

    with logistic_regression_lock:
        if logistic_regression_state is None:
            from Logistic_Regression.train_logistic_regression import (
                load_model as load_logistic_regression_model,
                predict_message as predict_logistic_regression_message,
            )

            logistic_regression_state = (
                load_logistic_regression_model(),
                predict_logistic_regression_message,
            )

    return logistic_regression_state


def predict_with_logistic_regression(message):
    (trained_state, predict_logistic_regression_message) = (
        load_logistic_regression_state()
    )
    trained_model, decision_threshold, positive_label = trained_state
    result = predict_logistic_regression_message(
        message,
        trained_model,
        decision_threshold,
        positive_label,
    )
    result.update(
        {
            "spam_indicators": find_keyword_indicators(
                message,
                SPAM_KEYWORD_GROUPS,
            ),
            "ham_indicators": find_keyword_indicators(
                message,
                HAM_KEYWORD_GROUPS,
            ),
        }
    )
    return result


def load_tfidf_mlp_state():
    global tfidf_mlp_state

    with tfidf_mlp_lock:
        if tfidf_mlp_state is None:
            from Multilayer_Perceptron.train_multilayer_perceptron import (
                load_trained_model as load_tfidf_mlp_model,
                predict_message as predict_tfidf_mlp_message,
            )

            tfidf_mlp_state = (
                load_tfidf_mlp_model(),
                predict_tfidf_mlp_message,
            )

    return tfidf_mlp_state


def predict_with_tfidf_mlp(message):
    (trained_state, predict_tfidf_mlp_message) = load_tfidf_mlp_state()
    trained_model, decision_threshold = trained_state
    result = predict_tfidf_mlp_message(
        message,
        trained_model,
        decision_threshold,
    )
    result["threshold"] = decision_threshold
    return add_keyword_evidence(result, message)


def load_cnn_1d_state():
    global cnn_1d_state

    with cnn_1d_lock:
        if cnn_1d_state is None:
            from Convolutional_Neural_Network_1D.train_convolutional_neural_network_1d import (
                load_trained_model as load_cnn_1d_model,
                predict_message as predict_cnn_1d_message,
            )

            cnn_1d_state = (
                load_cnn_1d_model(),
                predict_cnn_1d_message,
            )

    return cnn_1d_state


def predict_with_cnn_1d(message):
    trained_state, predict_cnn_1d_message = load_cnn_1d_state()
    result = predict_cnn_1d_message(message, *trained_state)
    result["threshold"] = result["decision_threshold"]
    return add_keyword_evidence(result, message)


def load_lstm_state():
    global lstm_state

    with lstm_lock:
        if lstm_state is None:
            from Long_Short_Term_Memory.train_long_short_term_memory import (
                load_trained_model as load_lstm_model,
                predict_message as predict_lstm_message,
            )

            lstm_state = (
                load_lstm_model(),
                predict_lstm_message,
            )

    return lstm_state


def predict_with_lstm(message):
    trained_state, predict_lstm_message = load_lstm_state()
    result = predict_lstm_message(message, *trained_state)
    result["threshold"] = result["decision_threshold"]
    return add_keyword_evidence(result, message)


def load_bilstm_state():
    global bilstm_state

    with bilstm_lock:
        if bilstm_state is None:
            from Bidirectional_Long_Short_Term_Memory.train_BiLSTM import (
                load_trained_model as load_bilstm_model,
                predict_message as predict_bilstm_message,
            )

            bilstm_state = (
                load_bilstm_model(),
                predict_bilstm_message,
            )

    return bilstm_state


def predict_with_bilstm(message):
    trained_state, predict_bilstm_message = load_bilstm_state()
    result = predict_bilstm_message(message, *trained_state)
    result["threshold"] = result["decision_threshold"]
    return add_keyword_evidence(result, message)


def load_random_forest_state():
    global random_forest_artifact_signature, random_forest_state

    with random_forest_lock:
        from Random_Forest.perdict_train_random_forest import (
            CONFIG_PATH as random_forest_config_path,
            MODEL_PATH as random_forest_model_path,
            load_model as load_random_forest_model,
            predict_message as predict_random_forest_message,
        )

        artifact_paths = (
            random_forest_model_path,
            random_forest_config_path,
        )
        artifact_signature = tuple(
            (path.stat().st_mtime_ns, path.stat().st_size)
            for path in artifact_paths
        )
        if (
            random_forest_state is None
            or artifact_signature != random_forest_artifact_signature
        ):
            loaded_model = load_random_forest_model()
            loaded_signature = tuple(
                (path.stat().st_mtime_ns, path.stat().st_size)
                for path in artifact_paths
            )
            if loaded_signature != artifact_signature:
                raise RuntimeError(
                    "Random Forest artifacts changed while loading; retry "
                    "the prediction."
                )
            random_forest_state = (
                loaded_model,
                predict_random_forest_message,
            )
            random_forest_artifact_signature = loaded_signature

    return random_forest_state


def predict_with_random_forest(message):
    loaded, predict_random_forest_message = load_random_forest_state()
    result = predict_random_forest_message(message, *loaded)
    return add_keyword_evidence(result, message)


def add_keyword_evidence(result, message):
    spam_indicators = find_keyword_indicators(
        message,
        SPAM_KEYWORD_GROUPS,
    )
    ham_indicators = find_keyword_indicators(
        message,
        HAM_KEYWORD_GROUPS,
    )
    matching_phrases = find_matching_phrases(
        message,
        SPAM_KEYWORD_GROUPS,
    )
    existing_model_evidence = result.get("model_evidence")
    if not isinstance(existing_model_evidence, list):
        existing_model_evidence = []

    result.update(
        {
            "evidence_sufficient": True,
            "spam_indicators": spam_indicators,
            "ham_indicators": ham_indicators,
            "model_evidence": list(dict.fromkeys(
                existing_model_evidence + matching_phrases
            )),
        }
    )
    if result.get("predicted_label") == 1:
        ensure_spam_evidence(message, 1, result)
    return result


def find_matching_phrases(message, keyword_groups):
    normalized = re.sub(
        r"\s+",
        " ",
        normalize_vietnamese_text(message).lower().strip(),
    )
    return list(
        dict.fromkeys(
            keyword
            for keywords in keyword_groups.values()
            for keyword in keywords
            if re.search(
                rf"(?<!\w){re.escape(keyword)}(?!\w)",
                normalized,
            )
        )
    )


whisper_model = None
whisper_lock = threading.Lock()


def configure_local_ffmpeg():
    try:
        import imageio_ffmpeg

        ffmpeg_dir = BASE_DIR / "output" / "ffmpeg"
        ffmpeg_dir.mkdir(parents=True, exist_ok=True)
        ffmpeg_path = ffmpeg_dir / "ffmpeg.exe"
        source_path = imageio_ffmpeg.get_ffmpeg_exe()

        if not ffmpeg_path.exists():
            shutil.copyfile(source_path, ffmpeg_path)

        os.environ["PATH"] = str(ffmpeg_dir) + os.pathsep + os.environ.get("PATH", "")
    except Exception as error:
        print("FFmpeg setup warning:", error)


configure_local_ffmpeg()


def transcribe_audio_file(audio_path, language):
    global whisper_model

    with whisper_lock:
        if whisper_model is None:
            import whisper

            device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
            whisper_model = whisper.load_model("base", device=device)

        import whisper

        options = {
            "task": "transcribe",
            "fp16": False,
        }
        if language in ("vi", "en"):
            options["language"] = "vi" if language == "vi" else "en"

        result = whisper_model.transcribe(
            str(audio_path),
            **options
        )
        return str(result.get("text", "")).strip()


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>AI Spam/Scam Detector</title>
  <style>
    :root {
      --bg: #07111f;
      --panel: rgba(13, 28, 48, 0.94);
      --panel-2: rgba(18, 38, 64, 0.78);
      --border: rgba(148, 163, 184, 0.16);
      --text: #f8fafc;
      --muted: #94a3b8;
      --cyan: #22d3ee;
      --blue: #3b82f6;
      --green: #34d399;
      --red: #fb7185;
      --amber: #fbbf24;
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      min-height: 100vh;
      font-family: Inter, "Segoe UI", system-ui, -apple-system, sans-serif;
      color: var(--text);
      background:
        radial-gradient(circle at 15% 15%, rgba(34, 211, 238, 0.11), transparent 25rem),
        radial-gradient(circle at 85% 80%, rgba(59, 130, 246, 0.12), transparent 28rem),
        var(--bg);
    }

    body::before {
      content: "";
      position: fixed;
      inset: 0;
      pointer-events: none;
      background-image:
        linear-gradient(rgba(148, 163, 184, 0.025) 1px, transparent 1px),
        linear-gradient(90deg, rgba(148, 163, 184, 0.025) 1px, transparent 1px);
      background-size: 32px 32px;
    }

    .shell {
      position: relative;
      width: min(1180px, calc(100% - 40px));
      margin: 0 auto;
      padding: 42px 0 48px;
    }

    .topbar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 24px;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
    }

    .brand-mark {
      width: 44px;
      height: 44px;
      display: grid;
      place-items: center;
      border-radius: 14px;
      background: linear-gradient(135deg, var(--cyan), var(--blue));
      box-shadow: 0 10px 30px rgba(34, 211, 238, 0.22);
      font-size: 22px;
    }

    .brand h1 {
      margin: 0;
      font-size: 20px;
      letter-spacing: -0.02em;
    }

    .brand p {
      margin: 3px 0 0;
      color: var(--muted);
      font-size: 12px;
    }

    .status {
      display: flex;
      align-items: center;
      gap: 8px;
      color: #cbd5e1;
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 8px 12px;
      background: rgba(15, 23, 42, 0.72);
      font-size: 12px;
    }

    .status-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--green);
      box-shadow: 0 0 12px var(--green);
    }

    .top-actions {
      display: flex;
      align-items: center;
      gap: 10px;
    }

    .settings {
      display: flex;
      align-items: center;
      gap: 8px;
      height: 38px;
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 0 10px;
      background: rgba(15, 23, 42, 0.72);
    }

    .settings label {
      color: var(--muted);
      font-size: 11px;
    }

    .settings select {
      border: 0;
      outline: 0;
      color: var(--text);
      background: transparent;
      font: 600 12px "Segoe UI", sans-serif;
      cursor: pointer;
    }

    .settings select option {
      color: #0f172a;
    }

    .main-nav {
      display: flex;
      gap: 8px;
      margin: 0 0 22px;
      padding: 6px;
      width: fit-content;
      border: 1px solid var(--border);
      border-radius: 15px;
      background: rgba(15, 23, 42, 0.62);
    }

    .nav-btn {
      border: 1px solid transparent;
      border-radius: 10px;
      padding: 10px 15px;
      color: var(--muted);
      background: transparent;
      font: 650 12px "Segoe UI", sans-serif;
      cursor: pointer;
      transition: 0.18s ease;
    }

    .nav-btn:hover { color: var(--text); }

    .nav-btn.active {
      color: #e0f2fe;
      border-color: rgba(34, 211, 238, 0.18);
      background: linear-gradient(135deg, rgba(34, 211, 238, 0.15), rgba(59, 130, 246, 0.14));
      box-shadow: 0 5px 18px rgba(34, 211, 238, 0.08);
    }

    .page-view { display: none; }
    .page-view.active { display: block; animation: page-enter 0.28s ease both; }

    @keyframes page-enter {
      from { opacity: 0; transform: translateY(7px); }
      to { opacity: 1; transform: translateY(0); }
    }

    .learn-hero {
      position: relative;
      overflow: hidden;
      margin-bottom: 20px;
      border: 1px solid rgba(34, 211, 238, 0.18);
      border-radius: 24px;
      padding: clamp(24px, 5vw, 46px);
      background:
        radial-gradient(circle at 88% 18%, rgba(34, 211, 238, 0.16), transparent 18rem),
        linear-gradient(120deg, rgba(15, 35, 59, 0.97), rgba(10, 23, 42, 0.94));
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.2);
    }

    .learn-kicker {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      margin-bottom: 14px;
      color: #67e8f9;
      font-size: 11px;
      font-weight: 750;
      letter-spacing: 0.14em;
      text-transform: uppercase;
    }

    .learn-hero h2 {
      max-width: 720px;
      margin: 0;
      font-size: clamp(27px, 4vw, 42px);
      line-height: 1.12;
      letter-spacing: -0.045em;
    }

    .learn-hero p {
      max-width: 700px;
      margin: 14px 0 0;
      color: #a9bad0;
      font-size: 14px;
      line-height: 1.75;
    }

    .learn-section { margin: 26px 0; }

    .learn-section-heading {
      display: flex;
      align-items: end;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 14px;
    }

    .learn-section-heading h3 {
      margin: 0;
      font-size: 18px;
      letter-spacing: -0.025em;
    }

    .learn-section-heading p {
      max-width: 500px;
      margin: 0;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.5;
      text-align: right;
    }

    .learn-cards {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 14px;
    }

    .learn-card {
      min-height: 180px;
      border: 1px solid var(--border);
      border-radius: 18px;
      padding: 20px;
      background: linear-gradient(145deg, rgba(17, 34, 55, 0.88), rgba(10, 23, 40, 0.88));
    }

    .learn-card-icon {
      width: 40px;
      height: 40px;
      display: grid;
      place-items: center;
      margin-bottom: 15px;
      border: 1px solid rgba(34, 211, 238, 0.14);
      border-radius: 13px;
      background: rgba(34, 211, 238, 0.08);
      font-size: 19px;
    }

    .learn-card h4 { margin: 0 0 8px; font-size: 14px; }
    .learn-card p { margin: 0; color: var(--muted); font-size: 12px; line-height: 1.7; }

    .steps {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 11px;
      counter-reset: scam-step;
    }

    .step-card {
      position: relative;
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 18px;
      background: rgba(13, 28, 48, 0.76);
      counter-increment: scam-step;
    }

    .step-card::before {
      content: "0" counter(scam-step);
      display: block;
      margin-bottom: 14px;
      color: var(--cyan);
      font-size: 11px;
      font-weight: 800;
      letter-spacing: 0.12em;
    }

    .step-card h4 { margin: 0 0 7px; font-size: 13px; }
    .step-card p { margin: 0; color: var(--muted); font-size: 11px; line-height: 1.65; }

    .safety-panel {
      display: grid;
      grid-template-columns: minmax(0, 0.8fr) minmax(0, 1.2fr);
      gap: 20px;
      align-items: center;
      border: 1px solid rgba(52, 211, 153, 0.2);
      border-radius: 20px;
      padding: 22px;
      background: linear-gradient(135deg, rgba(6, 78, 59, 0.18), rgba(13, 28, 48, 0.85));
    }

    .safety-panel h3 { margin: 0 0 8px; font-size: 18px; }
    .safety-panel p { margin: 0; color: var(--muted); font-size: 12px; line-height: 1.7; }

    .safety-list {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px 16px;
      margin: 0;
      padding: 0;
      list-style: none;
    }

    .safety-list li {
      display: flex;
      gap: 9px;
      color: #d5e4f2;
      font-size: 11px;
      line-height: 1.55;
    }

    .safety-list li::before {
      content: "✓";
      flex: 0 0 auto;
      color: var(--green);
      font-weight: 900;
    }

    .learn-note {
      margin-top: 14px;
      border-left: 3px solid var(--amber);
      padding: 10px 13px;
      color: #cbd5e1;
      background: rgba(251, 191, 36, 0.06);
      font-size: 11px;
      line-height: 1.6;
    }

    .grid {
      display: grid;
      grid-template-columns: minmax(0, 1.12fr) minmax(330px, 0.88fr);
      gap: 20px;
    }

    .card {
      border: 1px solid var(--border);
      border-radius: 24px;
      background: var(--panel);
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.22);
      backdrop-filter: blur(16px);
    }

    .input-card { padding: 26px; }

    .card-title {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 14px;
    }

    .card-title h2 {
      margin: 0;
      font-size: 15px;
    }

    .count {
      color: var(--muted);
      font-size: 12px;
    }

    .model-picker {
      display: grid;
      gap: 8px;
      margin: 0 0 14px;
    }

    .model-picker label {
      color: var(--muted);
      font-size: 12px;
      font-weight: 650;
    }

    .model-picker select {
      width: 100%;
      min-height: 42px;
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 0 12px;
      color: var(--text);
      background: rgba(3, 12, 24, 0.72);
      font: 600 13px "Segoe UI", sans-serif;
      cursor: pointer;
    }

    .model-picker select:focus {
      outline: none;
      border-color: rgba(34, 211, 238, 0.55);
      box-shadow: 0 0 0 4px rgba(34, 211, 238, 0.07);
    }

    .model-picker option { color: #0f172a; }

    .model-explanation {
      margin: 12px 0 0;
      color: var(--muted);
      font-size: 11px;
      line-height: 1.55;
    }

    textarea {
      width: 100%;
      min-height: 225px;
      resize: vertical;
      border: 1px solid var(--border);
      border-radius: 16px;
      outline: none;
      padding: 18px;
      color: var(--text);
      background: rgba(3, 12, 24, 0.72);
      font: 15px/1.65 "Segoe UI", sans-serif;
      transition: 0.2s ease;
    }

    textarea:focus {
      border-color: rgba(34, 211, 238, 0.55);
      box-shadow: 0 0 0 4px rgba(34, 211, 238, 0.07);
    }

    textarea::placeholder { color: #64748b; }

    .voice-toolbar {
      display: flex;
      align-items: center;
      gap: 10px;
      margin: 10px 0 14px;
    }

    .mic-btn {
      width: 46px;
      height: 46px;
      flex: 0 0 46px;
      display: grid;
      place-items: center;
      border: 1px solid rgba(34, 211, 238, 0.22);
      border-radius: 14px;
      color: #a5f3fc;
      background: linear-gradient(145deg, rgba(34, 211, 238, 0.13), rgba(59, 130, 246, 0.10));
      cursor: pointer;
      font-size: 21px;
      transition: 0.2s ease;
    }

    .mic-btn:hover {
      transform: translateY(-1px);
      border-color: rgba(34, 211, 238, 0.48);
    }

    .mic-btn.listening {
      color: white;
      background: linear-gradient(145deg, #fb7185, #ef4444);
      border-color: #fb7185;
      box-shadow: 0 0 0 6px rgba(251, 113, 133, 0.08), 0 12px 30px rgba(239, 68, 68, 0.20);
      animation: voice-pulse 1.35s infinite;
    }

    .audio-upload {
      display: flex;
      align-items: center;
      gap: 10px;
      min-height: 46px;
      margin: 0 0 14px;
      border: 1px dashed rgba(148, 163, 184, 0.24);
      border-radius: 14px;
      padding: 8px 10px;
      background: rgba(15, 23, 42, 0.42);
    }

    .audio-upload input {
      position: absolute;
      width: 1px;
      height: 1px;
      overflow: hidden;
      opacity: 0;
    }

    .upload-btn {
      flex: 0 0 auto;
      height: 30px;
      display: inline-flex;
      align-items: center;
      gap: 7px;
      border: 1px solid rgba(59, 130, 246, 0.26);
      border-radius: 9px;
      padding: 0 10px;
      color: #bfdbfe;
      background: rgba(59, 130, 246, 0.10);
      cursor: pointer;
      font-size: 11px;
      font-weight: 700;
    }

    .upload-btn:hover {
      border-color: rgba(96, 165, 250, 0.48);
      background: rgba(59, 130, 246, 0.16);
    }

    .audio-name {
      min-width: 0;
      flex: 1;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      color: var(--muted);
      font-size: 11px;
    }

    @keyframes voice-pulse {
      50% { box-shadow: 0 0 0 10px rgba(251, 113, 133, 0), 0 12px 30px rgba(239, 68, 68, 0.20); }
    }

    .voice-info {
      min-width: 0;
      flex: 1;
    }

    .voice-info strong {
      display: block;
      margin-bottom: 3px;
      color: #cbd5e1;
      font-size: 12px;
    }

    .voice-status {
      color: var(--muted);
      font-size: 11px;
    }

    .voice-status.live {
      color: #fda4af;
    }

    .examples {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin: 14px 0 18px;
    }

    .example {
      border: 1px solid var(--border);
      border-radius: 999px;
      color: #cbd5e1;
      background: rgba(30, 41, 59, 0.55);
      padding: 7px 11px;
      cursor: pointer;
      font-size: 12px;
    }

    .example:hover {
      border-color: rgba(34, 211, 238, 0.42);
      color: var(--text);
    }

    .analyze-btn {
      width: 100%;
      height: 52px;
      border: none;
      border-radius: 14px;
      color: #05111d;
      background: linear-gradient(135deg, #67e8f9, #38bdf8);
      font-weight: 800;
      font-size: 14px;
      cursor: pointer;
      box-shadow: 0 14px 34px rgba(56, 189, 248, 0.18);
      transition: transform 0.18s ease, box-shadow 0.18s ease;
    }

    .analyze-btn:hover {
      transform: translateY(-2px);
      box-shadow: 0 18px 38px rgba(56, 189, 248, 0.24);
    }

    .analyze-btn:disabled {
      opacity: 0.55;
      cursor: wait;
      transform: none;
    }

    .result-card {
      padding: 26px;
      min-height: 440px;
    }

    .empty {
      height: 385px;
      display: grid;
      place-items: center;
      text-align: center;
      color: var(--muted);
    }

    .empty-icon {
      width: 76px;
      height: 76px;
      display: grid;
      place-items: center;
      margin: 0 auto 16px;
      border-radius: 24px;
      border: 1px solid var(--border);
      background: var(--panel-2);
      font-size: 32px;
    }

    .empty h3 { margin: 0 0 7px; color: #cbd5e1; }
    .empty p { max-width: 260px; margin: 0 auto; font-size: 13px; line-height: 1.6; }

    .result { display: none; }

    .classification-row {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 12px;
    }

    .classification {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      border-radius: 999px;
      padding: 9px 13px;
      font-weight: 800;
      font-size: 13px;
    }

    .classification.spam {
      color: #fecdd3;
      background: rgba(251, 113, 133, 0.12);
      border: 1px solid rgba(251, 113, 133, 0.24);
    }

    .classification.ham {
      color: #a7f3d0;
      background: rgba(52, 211, 153, 0.10);
      border: 1px solid rgba(52, 211, 153, 0.22);
    }

    .classification.uncertain {
      color: #fde68a;
      background: rgba(251, 191, 36, 0.10);
      border: 1px solid rgba(251, 191, 36, 0.22);
    }

    .confidence {
      color: var(--muted);
      font-size: 12px;
    }

    .risk-meter {
      margin: 20px 0 16px;
      padding: 16px;
      border: 1px solid var(--border);
      border-radius: 16px;
      background: linear-gradient(145deg, rgba(15, 23, 42, 0.72), rgba(30, 41, 59, 0.42));
    }

    .risk-meter,
    .risk-meter-head span,
    .risk-meter-number,
    .risk-scale {
      color: #fff !important;
    }

    .risk-meter-head {
      display: flex;
      justify-content: space-between;
      align-items: end;
      margin-bottom: 12px;
    }

    .risk-meter-head span {
      color: var(--muted);
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.12em;
    }

    .risk-meter-number {
      color: var(--text);
      font-size: 30px;
      line-height: 1;
      font-weight: 800;
      letter-spacing: -0.04em;
    }

    .risk-track {
      position: relative;
      height: 12px;
      border-radius: 999px;
      background: linear-gradient(90deg,
        var(--green) 0 35%,
        var(--amber) 35% 65%,
        var(--red) 65% 100%);
      box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.06);
    }

    .risk-marker {
      position: absolute;
      top: 50%;
      left: 0%;
      width: 18px;
      height: 18px;
      transform: translate(-50%, -50%);
      border: 3px solid #f8fafc;
      border-radius: 50%;
      background: #0f172a;
      box-shadow: 0 4px 16px rgba(0, 0, 0, 0.42);
      transition: left 700ms cubic-bezier(.2,.8,.2,1);
    }

    .risk-scale {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      margin-top: 9px;
      color: var(--muted);
      font-size: 10px;
    }

    .risk-scale span:nth-child(2) { text-align: center; }
    .risk-scale span:last-child { text-align: right; }

    .section {
      border-top: 1px solid var(--border);
      padding-top: 15px;
      margin-top: 15px;
    }

    .section-title {
      margin-bottom: 9px;
      color: #cbd5e1;
      font-size: 12px;
      font-weight: 700;
    }

    .chips {
      display: flex;
      flex-wrap: wrap;
      gap: 7px;
    }

    .chip {
      border-radius: 8px;
      padding: 7px 9px;
      font-size: 11px;
      line-height: 1.2;
    }

    .chip.spam {
      color: #fecdd3;
      background: rgba(251, 113, 133, 0.09);
      border: 1px solid rgba(251, 113, 133, 0.16);
    }

    .chip.ham {
      color: #a7f3d0;
      background: rgba(52, 211, 153, 0.08);
      border: 1px solid rgba(52, 211, 153, 0.16);
    }

    .chip.neutral {
      color: #bfdbfe;
      background: rgba(59, 130, 246, 0.08);
      border: 1px solid rgba(59, 130, 246, 0.16);
    }

    .warning {
      display: flex;
      align-items: flex-start;
      gap: 12px;
      margin: 16px 0 0;
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 14px;
      color: #cbd5e1;
      background: rgba(15, 23, 42, 0.60);
      font-size: 12px;
      line-height: 1.55;
    }

    .warning.spam-warning {
      border-color: rgba(251, 113, 133, 0.32);
      background: linear-gradient(135deg, rgba(127, 29, 29, 0.25), rgba(15, 23, 42, 0.78));
    }

    .warning.ham-warning {
      border-color: rgba(52, 211, 153, 0.22);
      background: rgba(6, 78, 59, 0.14);
    }

    .warning.uncertain-warning {
      border-color: rgba(251, 191, 36, 0.28);
      background: rgba(120, 53, 15, 0.16);
    }

    .warning-icon {
      flex: 0 0 30px;
      width: 30px;
      height: 30px;
      display: grid;
      place-items: center;
      border-radius: 10px;
      background: rgba(255, 255, 255, 0.07);
      font-size: 16px;
    }

    .warning-content { min-width: 0; }

    .warning-title {
      display: block;
      margin-bottom: 6px;
      color: #fff;
      font-size: 13px;
      font-weight: 800;
    }

    .warning ul {
      margin: 0;
      padding-left: 18px;
    }

    .warning li + li { margin-top: 4px; }

    .warning-threshold {
      display: block;
      margin-top: 8px;
      color: var(--muted);
      font-size: 10px;
    }

    .error {
      color: #fecdd3;
      background: rgba(251, 113, 133, 0.1);
      border: 1px solid rgba(251, 113, 133, 0.18);
      border-radius: 12px;
      padding: 12px;
      font-size: 13px;
    }

    :root {
      --bg: #f4f8f4;
      --panel: rgba(255, 255, 255, 0.96);
      --panel-2: #f7faf6;
      --border: rgba(69, 94, 75, 0.14);
      --text: #304139;
      --muted: #7a8980;
      --cyan: #5d8f6e;
      --blue: #86a98b;
      --green: #719478;
      --red: #c97b73;
      --amber: #b99a62;
      --font-family: "Segoe UI Variable", "Aptos", "Inter", "Segoe UI", system-ui, sans-serif;
    }

    body {
      font-family: var(--font-family);
      line-height: 1.55;
      -webkit-font-smoothing: antialiased;
      background:
        radial-gradient(ellipse at 8% 0%, rgba(125, 172, 142, 0.13), transparent 36rem),
        radial-gradient(ellipse at 100% 32%, rgba(143, 177, 150, 0.10), transparent 36rem),
        var(--bg);
    }

    button, textarea, select { font-family: var(--font-family); }

    .brand h1, .checker-hero h2, .learn-hero h2, .card-title h2,
    .learn-section-heading h3, .learn-card h4, .step-card h4, .safety-panel h3 {
      font-family: var(--font-family);
      letter-spacing: -0.02em;
    }

    body::before {
      background-image:
        linear-gradient(rgba(69, 94, 75, 0.022) 1px, transparent 1px),
        linear-gradient(90deg, rgba(69, 94, 75, 0.022) 1px, transparent 1px);
    }

    .shell {
      width: min(1240px, calc(100% - 48px));
      padding-top: 28px;
    }

    .topbar {
      position: relative;
      margin-bottom: 18px;
      border: 1px solid var(--border);
      border-radius: 20px;
      padding: 13px 17px;
      background: rgba(255, 255, 255, 0.86);
      box-shadow: 0 12px 34px rgba(34, 65, 65, 0.07);
      backdrop-filter: blur(20px);
    }

    .brand-mark {
      width: 46px;
      height: 46px;
      border: 1px solid rgba(255, 255, 255, 0.22);
      border-radius: 15px;
      color: #fff;
      background: linear-gradient(145deg, #78aa89 0%, #6f9c79 58%, #91ad91 100%);
      box-shadow: 0 8px 26px rgba(101, 151, 128, 0.18);
    }

    .brand h1 { font-size: 17px; font-weight: 750; }
    .brand p { color: var(--muted); font-size: 11px; }

    .status, .settings {
      color: #536e6f;
      border-color: var(--border);
      background: rgba(246, 250, 249, 0.9);
    }

    .settings select {
      color: #3d6148;
    }

    .main-nav {
      width: 100%;
      gap: 5px;
      margin-bottom: 20px;
      border-color: var(--border);
      border-radius: 14px;
      padding: 5px;
      background: rgba(255, 255, 255, 0.72);
    }

    .nav-btn {
      min-height: 39px;
      padding: 9px 16px;
      font-size: 12px;
      color: #738788;
    }

    .nav-btn.active {
      color: #456b55;
      border-color: rgba(101, 151, 128, 0.20);
      background: linear-gradient(135deg, rgba(125, 172, 142, 0.18), rgba(143, 177, 150, 0.13));
    }

    .checker-hero {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 250px;
      gap: 24px;
      align-items: center;
      margin-bottom: 18px;
      border: 1px solid rgba(88, 123, 94, 0.15);
      border-radius: 22px;
      padding: 25px 28px;
      background:
        radial-gradient(ellipse at 88% 40%, rgba(143, 177, 150, 0.13), transparent 20rem),
        linear-gradient(115deg, rgba(255, 255, 255, 0.98), rgba(239, 247, 239, 0.97));
      box-shadow: 0 16px 38px rgba(34, 65, 65, 0.07);
    }

    .checker-kicker {
      color: #5d8a70;
      font-size: 10px;
      font-weight: 800;
      letter-spacing: 0.16em;
      text-transform: uppercase;
    }

    .checker-hero h2 {
      max-width: 720px;
      margin: 9px 0 7px;
      font-size: clamp(22px, 3vw, 30px);
      line-height: 1.18;
      letter-spacing: -0.035em;
    }

    .checker-hero p {
      max-width: 700px;
      margin: 0;
      color: #728278;
      font-size: 12px;
      line-height: 1.65;
    }

    .checker-summary {
      border: 1px solid rgba(69, 94, 75, 0.11);
      border-radius: 15px;
      padding: 14px;
      background: rgba(255, 255, 255, 0.78);
    }

    .checker-summary-label {
      display: block;
      margin-bottom: 10px;
      color: #789091;
      font-size: 9px;
      font-weight: 750;
      letter-spacing: 0.13em;
      text-transform: uppercase;
    }

    .feature-pills {
      display: flex;
      flex-wrap: wrap;
      gap: 7px;
    }

    .feature-pill {
      border: 1px solid rgba(101, 151, 128, 0.18);
      border-radius: 999px;
      padding: 6px 8px;
      color: #567365;
      background: rgba(125, 172, 142, 0.10);
      font-size: 10px;
      white-space: nowrap;
    }

    .grid { gap: 18px; }

    .card {
      border-color: var(--border);
      border-radius: 21px;
      background: linear-gradient(155deg, rgba(255, 255, 255, 0.99), rgba(249, 251, 247, 0.98));
      box-shadow: 0 22px 54px rgba(34, 65, 65, 0.08);
    }

    .input-card, .result-card { padding: 24px; }
    .card-title { margin-bottom: 13px; }
    .card-title h2 { font-size: 14px; font-weight: 750; }

    textarea {
      min-height: 215px;
      border-color: rgba(69, 94, 75, 0.17);
      border-radius: 14px;
      background: #fafcf9;
      color: #304139;
    }

    textarea:focus {
      border-color: rgba(101, 151, 128, 0.62);
      box-shadow: 0 0 0 4px rgba(101, 151, 128, 0.11);
    }

    .example {
      border-color: rgba(69, 94, 75, 0.13);
      color: #5b6e62;
      background: rgba(247, 250, 246, 0.96);
      transition: 0.18s ease;
    }

    .example:hover { transform: translateY(-1px); }

    .analyze-btn {
      position: relative;
      overflow: hidden;
      height: 50px;
      border-radius: 13px;
      color: #fff;
      background: linear-gradient(105deg, #4f865f, #578b69 58%, #6c9670);
      box-shadow: 0 12px 27px rgba(88, 132, 113, 0.18);
      letter-spacing: 0.035em;
    }

    .analyze-btn:hover { box-shadow: 0 16px 32px rgba(88, 132, 113, 0.24); }

    .result-card { min-height: 430px; }

    .voice-info strong, .empty h3, .section-title { color: #4a6253; }
    .empty-icon { color: #659780; }
    .example:hover { border-color: rgba(101, 151, 128, 0.38); }
    .mic-btn {
      border-color: rgba(101, 151, 128, 0.24);
      color: #5d8f6e;
      background: linear-gradient(145deg, rgba(125, 172, 142, 0.16), rgba(143, 177, 150, 0.11));
    }
    .mic-btn:hover { border-color: rgba(101, 151, 128, 0.44); }
    .audio-upload {
      border-color: rgba(101, 151, 128, 0.28);
      background: rgba(247, 250, 246, 0.88);
    }
    .upload-btn {
      border-color: rgba(101, 151, 128, 0.25);
      color: #4f765a;
      background: rgba(125, 172, 142, 0.11);
    }
    .upload-btn:hover {
      border-color: rgba(101, 151, 128, 0.42);
      background: rgba(125, 172, 142, 0.17);
    }

    .learn-hero {
      border-color: rgba(88, 123, 94, 0.15);
      background:
        radial-gradient(circle at 88% 18%, rgba(125, 172, 142, 0.13), transparent 19rem),
        linear-gradient(120deg, rgba(255, 255, 255, 0.99), rgba(240, 247, 239, 0.97));
    }

    .learn-card, .step-card {
      border-color: var(--border);
      background: linear-gradient(145deg, #fff, #f8faf6);
      transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
    }

    .learn-card:hover, .step-card:hover {
      transform: translateY(-3px);
      border-color: rgba(101, 151, 128, 0.32);
      box-shadow: 0 15px 32px rgba(34, 65, 65, 0.10);
    }

    .learn-card-icon {
      border-color: rgba(101, 151, 128, 0.17);
    background: linear-gradient(145deg, rgba(125, 172, 142, 0.15), rgba(143, 177, 150, 0.12));
    }

    .safety-panel {
      border-color: rgba(113, 148, 120, 0.20);
      background: linear-gradient(120deg, rgba(125, 172, 142, 0.10), rgba(255, 255, 255, 0.94));
    }

    .learn-note { border-radius: 0 10px 10px 0; }

    .learn-kicker { color: #5d8a70; }
    .learn-hero p, .learn-section-heading p, .learn-card p, .step-card p, .safety-panel p {
      color: #718078;
    }
    .step-card::before { color: #659780; }
    .safety-list li { color: #586d5e; }
    .learn-note { color: #786b4f; background: rgba(219, 194, 139, 0.15); }
    .risk-marker { border-color: #fff; background: #566a5d; }
    .classification.spam { color: #a75650; background: rgba(201, 123, 115, 0.09); border-color: rgba(201, 123, 115, 0.22); }
    .classification.ham { color: #4c7758; background: rgba(113, 148, 120, 0.09); border-color: rgba(113, 148, 120, 0.20); }
    .classification.uncertain { color: #876e3f; background: rgba(185, 154, 98, 0.11); border-color: rgba(185, 154, 98, 0.22); }
    .chip.spam { color: #a75650; background: rgba(201, 123, 115, 0.08); border-color: rgba(201, 123, 115, 0.16); }
    .chip.ham { color: #4c7758; background: rgba(113, 148, 120, 0.08); border-color: rgba(113, 148, 120, 0.16); }
    .chip.neutral { color: #58735e; background: rgba(143, 177, 150, 0.10); border-color: rgba(143, 177, 150, 0.18); }
    .warning { color: #506667; background: #f7faf9; }
    .warning-title { color: #526357; }
    .warning.spam-warning { border-color: rgba(201, 123, 115, 0.26); background: linear-gradient(135deg, #fcf1ed, #fffaf8); }
    .warning.ham-warning { border-color: rgba(113, 148, 120, 0.23); background: #f2f7f1; }
    .warning.uncertain-warning { border-color: rgba(185, 154, 98, 0.25); background: #faf7ee; }
    .warning-icon { background: rgba(86, 106, 93, 0.07); }
    .error { color: #a75650; background: #fcf3f0; border-color: rgba(201, 123, 115, 0.20); }

    @media (max-width: 850px) {
      .shell { width: min(100% - 32px, 680px); }
      .checker-hero { grid-template-columns: 1fr; }
      .checker-summary { max-width: none; }
      .feature-pills { gap: 6px; }
    }

    @media (max-width: 520px) {
      .shell { width: calc(100% - 24px); padding-top: 14px; }
      .topbar { padding: 11px; border-radius: 16px; }
      .brand { gap: 9px; }
      .brand-mark { width: 40px; height: 40px; }
      .brand h1 { font-size: 14px; }
      .brand p { font-size: 10px; }
      .checker-hero { padding: 20px; border-radius: 18px; }
      .input-card, .result-card { padding: 18px; }
      .nav-btn { font-size: 11px; }
    }

    @media (max-width: 850px) {
      .shell { width: min(100% - 24px, 680px); padding-top: 24px; }
      .grid { grid-template-columns: 1fr; }
      .learn-cards { grid-template-columns: 1fr; }
      .steps { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .safety-panel { grid-template-columns: 1fr; }
      .status { display: none; }
      textarea { min-height: 180px; }
    }

    @media (max-width: 520px) {
      .topbar { align-items: flex-start; }
      .brand h1 { font-size: 16px; }
      .top-actions { gap: 0; }
      .settings { padding: 0 7px; }
      .settings label { display: none; }
      .main-nav { width: 100%; }
      .nav-btn { flex: 1; padding-inline: 8px; }
      .learn-section-heading { display: block; }
      .learn-section-heading p { margin-top: 6px; text-align: left; }
      .safety-list { grid-template-columns: 1fr; }
    }

    /* Final visual layer */
    body {
      background:
        radial-gradient(circle at 5% 12%, rgba(153, 187, 160, 0.24), transparent 22rem),
        radial-gradient(circle at 96% 18%, rgba(211, 225, 197, 0.42), transparent 24rem),
        linear-gradient(145deg, #f3f7f1 0%, #eef4ef 48%, #f7f9f5 100%);
    }

    body::before {
      opacity: 0.72;
      background-image:
        radial-gradient(circle, rgba(91, 120, 99, 0.09) 1px, transparent 1px);
      background-size: 22px 22px;
      mask-image: linear-gradient(to bottom, rgba(0,0,0,.55), transparent 82%);
    }

    .shell {
      width: min(1180px, calc(100% - 48px));
      padding: 22px 0 56px;
    }

    .topbar {
      min-height: 68px;
      margin-bottom: 14px;
      border-radius: 18px;
      padding: 11px 13px;
      background: rgba(255, 255, 255, 0.78);
      box-shadow:
        0 14px 38px rgba(53, 78, 62, 0.07),
        inset 0 1px 0 rgba(255, 255, 255, 0.8);
    }

    .brand-mark {
      width: 44px;
      height: 44px;
      border-radius: 13px;
      font-size: 19px;
      box-shadow: 0 9px 22px rgba(88, 132, 113, 0.17);
    }

    .status, .settings {
      height: 38px;
      border-radius: 11px;
    }

    .main-nav {
      width: fit-content;
      margin: 0 0 14px;
      border-radius: 13px;
      background: rgba(255, 255, 255, 0.62);
      box-shadow: 0 8px 24px rgba(53, 78, 62, 0.04);
      backdrop-filter: blur(12px);
    }

    .nav-btn {
      min-height: 38px;
      border-radius: 9px;
    }

    .nav-btn.active {
      color: #365d46;
      box-shadow: 0 5px 14px rgba(101, 151, 128, 0.10);
    }

    .checker-hero {
      position: relative;
      overflow: hidden;
      grid-template-columns: minmax(0, 1fr) 264px;
      min-height: 142px;
      margin-bottom: 14px;
      border-radius: 20px;
      padding: 22px 26px;
      background:
        radial-gradient(circle at 82% 48%, rgba(139, 178, 151, 0.22), transparent 14rem),
        linear-gradient(120deg, rgba(255,255,255,.98), rgba(242,248,241,.96));
    }

    .checker-hero::after {
      content: "";
      position: absolute;
      right: 220px;
      top: -58px;
      width: 116px;
      height: 116px;
      border: 20px solid rgba(101, 151, 128, 0.055);
      border-radius: 50%;
      pointer-events: none;
    }

    .checker-hero h2 {
      margin-top: 7px;
      margin-bottom: 5px;
      font-size: clamp(23px, 3vw, 32px);
    }

    .checker-summary {
      position: relative;
      z-index: 1;
      border-radius: 13px;
      background: rgba(255, 255, 255, 0.72);
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.9);
    }

    .grid {
      gap: 14px;
      grid-template-columns: minmax(0, 1.08fr) minmax(340px, .92fr);
      align-items: start;
    }

    .card {
      border-radius: 18px;
      box-shadow:
        0 18px 44px rgba(53, 78, 62, 0.075),
        inset 0 1px 0 rgba(255, 255, 255, 0.78);
    }

    .input-card, .result-card {
      padding: 20px;
    }

    .card-title {
      margin-bottom: 10px;
    }

    .model-picker {
      margin-bottom: 10px;
      gap: 6px;
    }

    .model-picker select {
      min-height: 40px;
      border-radius: 10px;
      background:
        linear-gradient(90deg, #fafcf9, #fafcf9) padding-box,
        rgba(69,94,75,.16);
    }

    textarea {
      min-height: 198px;
      border-radius: 12px;
      padding: 15px 16px;
      background:
        linear-gradient(rgba(250,252,249,.96), rgba(250,252,249,.96)) padding-box,
        rgba(69,94,75,.17);
      box-shadow: inset 0 1px 2px rgba(53,78,62,.025);
    }

    .voice-toolbar {
      margin: 9px 0 10px;
    }

    .mic-btn {
      width: 42px;
      height: 42px;
      flex-basis: 42px;
      border-radius: 12px;
      font-size: 18px;
    }

    .audio-upload {
      min-height: 42px;
      margin-bottom: 10px;
      border-radius: 11px;
    }

    .examples {
      margin: 10px 0 12px;
    }

    .example {
      padding: 6px 10px;
      font-size: 11px;
    }

    .analyze-btn {
      height: 48px;
      border-radius: 12px;
      font-size: 13px;
    }

    .result-card {
      min-height: 430px;
    }

    .empty {
      height: 390px;
    }

    .empty-icon {
      width: 68px;
      height: 68px;
      border-radius: 20px;
      box-shadow: 0 12px 28px rgba(53,78,62,.08);
    }

    .classification {
      border-radius: 10px;
      padding: 8px 11px;
    }

    .risk-meter {
      margin: 14px 0 12px;
      border-radius: 13px;
      padding: 13px;
    }

    .risk-meter-number {
      font-size: 27px;
    }

    .risk-track {
      height: 10px;
    }

    .section {
      margin-top: 12px;
      padding-top: 12px;
    }

    .chip {
      border-radius: 7px;
      padding: 6px 8px;
    }

    .warning {
      margin-top: 12px;
      border-radius: 12px;
      padding: 12px;
    }

    .learn-hero {
      border-radius: 20px;
    }

    .learn-card, .step-card {
      border-radius: 16px;
    }

    @media (max-width: 850px) {
      .shell { width: calc(100% - 24px); }
      .topbar { min-height: 62px; }
      .main-nav { width: 100%; }
      .nav-btn { flex: 1; }
      .checker-hero { grid-template-columns: 1fr; }
      .checker-hero::after { right: -30px; }
      .checker-summary { display: none; }
      .grid { grid-template-columns: 1fr; }
    }

    @media (max-width: 520px) {
      .shell { width: calc(100% - 16px); padding-top: 8px; }
      .topbar { border-radius: 15px; padding: 9px; }
      .brand-mark { width: 38px; height: 38px; border-radius: 11px; }
      .brand h1 { max-width: 210px; font-size: 13px; }
      .brand p { font-size: 9px; }
      .main-nav { margin-bottom: 10px; }
      .nav-btn { min-height: 36px; font-size: 10px; }
      .checker-hero { min-height: 0; padding: 18px; border-radius: 16px; }
      .checker-hero h2 { font-size: 21px; }
      .checker-hero p { font-size: 11px; }
      .input-card, .result-card { padding: 16px; }
      textarea { min-height: 170px; }
      .examples { flex-wrap: nowrap; overflow-x: auto; padding-bottom: 3px; }
      .example { flex: 0 0 auto; }
      .classification-row { align-items: flex-start; gap: 8px; }
      .confidence { text-align: right; }
    }

    /* Blue visual theme */
    :root {
      --bg: #edf4fb;
      --panel: rgba(255, 255, 255, 0.97);
      --panel-2: #f4f8fd;
      --border: rgba(71, 112, 154, 0.14);
      --text: #20364d;
      --muted: #7187a0;
      --cyan: #38a9e8;
      --blue: #3b82f6;
      --green: #2f9f8f;
      --red: #dc6b78;
      --amber: #c59a54;
    }

    body {
      color: var(--text);
      background:
        radial-gradient(circle at 5% 12%, rgba(123, 179, 226, 0.24), transparent 22rem),
        radial-gradient(circle at 96% 18%, rgba(166, 207, 244, 0.38), transparent 24rem),
        linear-gradient(145deg, #eff6fc 0%, #eaf3fb 48%, #f6f9fd 100%);
    }

    body::before {
      background-image:
        radial-gradient(circle, rgba(70, 126, 178, 0.10) 1px, transparent 1px);
    }

    .topbar {
      border-color: rgba(76, 126, 174, 0.14);
      background: rgba(255, 255, 255, 0.82);
      box-shadow:
        0 14px 38px rgba(48, 94, 139, 0.08),
        inset 0 1px 0 rgba(255, 255, 255, 0.88);
    }

    .brand-mark {
      border-color: rgba(255, 255, 255, 0.28);
      color: #fff;
      background: linear-gradient(145deg, #4fadd9 0%, #397fc1 58%, #75b8df 100%);
      box-shadow: 0 9px 22px rgba(60, 139, 190, 0.20);
    }

    .brand p,
    .count,
    .audio-name,
    .voice-status,
    .model-picker label,
    .checker-hero p,
    .empty p,
    .confidence,
    .risk-meter-head span,
    .risk-scale,
    .model-explanation,
    .warning-threshold,
    .learn-hero p,
    .learn-section-heading p,
    .learn-card p,
    .step-card p,
    .safety-panel p {
      color: #7187a0;
    }

    .status, .settings,
    .main-nav,
    .checker-summary,
    .card,
    .audio-upload,
    .example,
    .learn-card,
    .step-card,
    .safety-panel {
      border-color: var(--border);
    }

    .status, .settings,
    .main-nav,
    .checker-summary {
      color: #58799b;
      background: rgba(247, 250, 254, 0.88);
    }

    .settings select {
      color: #356b9c;
    }

    .nav-btn {
      color: #728ba5;
    }

    .nav-btn.active {
      color: #315f8d;
      border-color: rgba(62, 143, 201, 0.20);
      background: linear-gradient(135deg, rgba(99, 174, 224, 0.18), rgba(112, 163, 210, 0.14));
      box-shadow: 0 5px 14px rgba(70, 143, 198, 0.10);
    }

    .checker-hero,
    .learn-hero {
      border-color: rgba(76, 126, 174, 0.15);
      background:
        radial-gradient(circle at 82% 48%, rgba(123, 179, 226, 0.20), transparent 14rem),
        linear-gradient(120deg, rgba(255,255,255,.99), rgba(239,247,254,.97));
    }

    .checker-hero::after {
      border-color: rgba(67, 145, 201, 0.055);
    }

    .checker-kicker,
    .learn-kicker,
    .step-card::before {
      color: #3f84b6;
    }

    .feature-pill {
      border-color: rgba(62, 143, 201, 0.18);
      color: #4a789f;
      background: rgba(99, 174, 224, 0.10);
    }

    .card {
      background: linear-gradient(155deg, rgba(255, 255, 255, 0.99), rgba(248, 251, 254, 0.98));
      box-shadow:
        0 18px 44px rgba(48, 94, 139, 0.08),
        inset 0 1px 0 rgba(255, 255, 255, 0.88);
    }

    textarea,
    .model-picker select {
      border-color: rgba(71, 112, 154, 0.17);
      color: #20364d;
      background: #fafdff;
    }

    textarea:focus,
    .model-picker select:focus {
      border-color: rgba(62, 143, 201, 0.62);
      box-shadow: 0 0 0 4px rgba(62, 143, 201, 0.10);
    }

    textarea::placeholder {
      color: #94a6ba;
    }

    .mic-btn {
      border-color: rgba(62, 143, 201, 0.24);
      color: #397fae;
      background: linear-gradient(145deg, rgba(99, 174, 224, 0.16), rgba(112, 163, 210, 0.11));
    }

    .mic-btn:hover {
      border-color: rgba(62, 143, 201, 0.44);
    }

    .audio-upload,
    .example {
      background: rgba(247, 250, 254, 0.92);
    }

    .upload-btn {
      border-color: rgba(62, 143, 201, 0.25);
      color: #3975a3;
      background: rgba(99, 174, 224, 0.11);
    }

    .upload-btn:hover,
    .example:hover {
      border-color: rgba(62, 143, 201, 0.42);
      background: rgba(99, 174, 224, 0.17);
    }

    .example {
      color: #597792;
    }

    .analyze-btn {
      color: #fff;
      background: linear-gradient(105deg, #397fc1, #4a91ca 58%, #65a7d5);
      box-shadow: 0 12px 27px rgba(56, 126, 184, 0.20);
    }

    .analyze-btn:hover {
      box-shadow: 0 16px 32px rgba(56, 126, 184, 0.26);
    }

    .learn-card,
    .step-card {
      background: linear-gradient(145deg, #fff, #f8fbfe);
    }

    .learn-card:hover,
    .step-card:hover {
      border-color: rgba(62, 143, 201, 0.32);
      box-shadow: 0 15px 32px rgba(48, 94, 139, 0.10);
    }

    .learn-card-icon {
      border-color: rgba(62, 143, 201, 0.17);
      background: linear-gradient(145deg, rgba(99, 174, 224, 0.15), rgba(112, 163, 210, 0.12));
    }

    .safety-panel {
      border-color: rgba(79, 144, 190, 0.20);
      background: linear-gradient(120deg, rgba(99, 174, 224, 0.10), rgba(255, 255, 255, 0.94));
    }

    .risk-marker {
      border-color: #fff;
      background: #4e78a0;
    }

    .classification.spam {
      color: #a75650;
      background: rgba(201, 123, 115, 0.09);
      border-color: rgba(201, 123, 115, 0.22);
    }

    .classification.ham {
      color: #347b83;
      background: rgba(72, 152, 172, 0.09);
      border-color: rgba(72, 152, 172, 0.20);
    }

    .classification.uncertain {
      color: #876e3f;
      background: rgba(185, 154, 98, 0.11);
      border-color: rgba(185, 154, 98, 0.22);
    }

    .chip.neutral,
    .chip.ham {
      color: #4d7397;
      background: rgba(99, 174, 224, 0.10);
      border-color: rgba(99, 174, 224, 0.18);
    }

    .warning {
      color: #506b80;
      background: #f7fafd;
    }

    .warning.ham-warning {
      border-color: rgba(72, 152, 172, 0.23);
      background: #eff7fa;
    }

    .warning.uncertain-warning {
      border-color: rgba(185, 154, 98, 0.25);
      background: #faf7ee;
    }
  </style>
</head>
<body>
  <main class="shell">
    <header class="topbar">
      <div class="brand">
        <img src="https://img.magnific.com/vector-mien-phi/nen-bao-dong-canh-bao-de-ngan-chan-gian-lan_1017-45281.jpg?semt=ais_hybrid&w=740&q=80" alt="A bold red scam alert ribbon with a yellow warning triangle and exclamation mark against a plain light background, displaying the urgent text SCAM ALERT" class="brand-mark" />
        <div>
          <h1 data-i18n="appTitle">Bộ phát hiện Spam / Scam bằng AI</h1>
          <p id="modelName" data-i18n="modelName">Nhóm 21: Hệ thống AI phát hiện và phân loại tin nhắn Spam/Scam</p>
        </div>
      </div>
      <div class="top-actions">
        <div class="status"><span class="status-dot"></span><span data-i18n="modelActive">Mô hình đang hoạt động</span></div>
        <div class="settings">
          <label for="languageSelect" data-i18n="language">Ngôn ngữ</label>
          <select id="languageSelect" aria-label="Ngôn ngữ">
            <option value="vi">Tiếng Việt</option>
            <option value="en">English</option>
          </select>
        </div>
      </div>
    </header>

    <nav class="main-nav" aria-label="Điều hướng chính">
      <button class="nav-btn active" type="button" data-page-target="checkerPage"
        data-i18n="navDetector">Kiểm tra tin nhắn</button>
      <button class="nav-btn" type="button" data-page-target="learnPage"
        data-i18n="navLearn">Nhận biết & phòng tránh</button>
    </nav>

    <section class="page-view active" id="checkerPage">
    <section class="checker-hero">
      <div>
        <span class="checker-kicker" data-i18n="checkerKicker">BẢO VỆ BẠN TRƯỚC TIN NHẮN ĐÁNG NGỜ</span>
        <h2 data-i18n="checkerHeadline">Dừng một nhịp. Kiểm tra trước khi phản hồi.</h2>
        <p id="checkerDescription" data-i18n="checkerDescription">Phân tích các cụm từ trong nội dung để hỗ trợ nhận diện dấu hiệu Spam/Scam. Không chia sẻ thông tin nhạy cảm chỉ vì một tin nhắn thúc giục.</p>
      </div>
      <div class="checker-summary">
        <span class="checker-summary-label" data-i18n="checkerFeatures">TÍNH NĂNG</span>
        <div class="feature-pills">
          <span class="feature-pill" data-i18n="featurePhrases">Phân tích cụm từ</span>
          <span class="feature-pill" data-i18n="featureVoice">Nhập văn bản & giọng nói</span>
          <span class="feature-pill" data-i18n="featureBilingual">Việt / English</span>
        </div>
      </div>
    </section>

    <div class="grid">
      <section class="card input-card">
        <div class="card-title">
          <h2 data-i18n="messageContent">Nội dung tin nhắn</h2>
          <span class="count" id="charCount" data-i18n="characters">0 ký tự</span>
        </div>

        <div class="model-picker">
          <label for="modelSelect" data-i18n="modelChoice">Chọn mô hình</label>
          <select id="modelSelect">
            <option value="mnb" data-i18n="mnbOption">MNB • TF-IDF</option>
            <option value="logistic_regression" data-i18n="logisticRegressionOption">Logistic Regression • TF-IDF</option>
            <option value="tfidf_mlp" data-i18n="tfidfMlpOption">Multilayer Perceptron • TF-IDF</option>
            <option value="cnn_1d" data-i18n="cnn1dOption">CNN 1D • Token + Embedding</option>
            <option value="lstm" data-i18n="lstmOption">LSTM • Token + Embedding</option>
            <option value="bilstm" data-i18n="bilstmOption">BiLSTM • Token + Embedding</option>
            <option value="linear_svm" data-i18n="linearSvmOption">Linear SVM • TF-IDF</option>
            <option value="random_forest" data-i18n="randomForestOption">Random Forest • mBERT</option>
            <option value="phobert" data-i18n="phobertOption">PhoBERT-base</option>
            <option value="phobert_mlp" data-i18n="phobertMLPOption">PhoBERT-base + MLP</option>
          </select>
        </div>

        <textarea id="messageInput" maxlength="5000"
          data-i18n-placeholder="messagePlaceholder"
          placeholder="Nhập hoặc dán tin nhắn SMS cần kiểm tra..."></textarea>

        <div class="voice-toolbar">
          <button class="mic-btn" id="micBtn" type="button" title="Chuyển giọng nói thành tin nhắn"
            aria-label="Bắt đầu ghi giọng nói">🎙</button>
          <div class="voice-info">
            <strong data-i18n="voiceInput">Nhập bằng giọng nói</strong>
            <span class="voice-status" id="voiceStatus" data-i18n="voiceHint">Nhấn micro và nói nội dung tin nhắn</span>
          </div>
        </div>

        <div class="audio-upload">
          <input id="audioFile" type="file"
            accept=".wav,.mp3,.m4a,.flac,.ogg,audio/*">
          <label class="upload-btn" for="audioFile">
            <span>📎</span>
            <span data-i18n="uploadAudio">Tải file âm thanh</span>
          </label>
          <span class="audio-name" id="audioName" data-i18n="noAudioFile">Chưa chọn file</span>
        </div>

        <div class="examples">
          <button class="example" type="button"
            data-text="Chúc mừng số điện thoại của quý khách đã may mắn trúng giải nhất chương trình tri ân khách hàng năm 2026 gồm 01 xe máy SH150i và 50 triệu đồng tiền mặt. Vui lòng liên hệ Zalo 09xx.xxx.xxx để làm thủ tục nhận giải."
            data-i18n="spamExample">Ví dụ Spam</button>
          <button class="example" type="button"
            data-text="Tai khoan cua ban da nhan duoc 500000 VND. Cam on ban da su dung dich vu."
            data-i18n="hamExample">Ví dụ hợp lệ</button>
          <button class="example" type="button"
            data-text="Chieu nay ban co ranh khong? Chung minh di ca phe nhe."
            data-i18n="personalExample">Tin nhắn cá nhân</button>
        </div>

        <button class="analyze-btn" id="analyzeBtn" type="button" data-i18n="analyze">PHÂN TÍCH TIN NHẮN</button>
      </section>

      <section class="card result-card">
        <div class="empty" id="emptyState">
          <div>
            <div class="empty-icon">◉</div>
            <h3 data-i18n="emptyTitle">Chưa có kết quả</h3>
            <p data-i18n="emptyText">Nhập nội dung tin nhắn và bấm phân tích để xem mức độ khả nghi.</p>
          </div>
        </div>

        <div class="result" id="resultState">
          <div class="classification-row">
            <span class="classification" id="classification"></span>
            <span class="confidence" id="confidence"></span>
          </div>

          <div class="risk-meter">
            <div class="risk-meter-head">
              <span id="riskMeterTitle" data-i18n="spamLevel">Mức Spam</span>
              <span class="risk-meter-number" id="probability">0%</span>
            </div>
            <div class="risk-track">
              <div class="risk-marker" id="riskMarker"></div>
            </div>
            <div class="risk-scale" id="riskScale">
              <span data-i18n="safe">An toàn</span>
              <span data-i18n="uncertain">Chưa rõ</span>
              <span data-i18n="dangerous">Rất nguy hiểm</span>
            </div>
              </div>

          <div id="resultSections"></div>
          <div class="warning" id="warning" role="status" aria-live="polite"></div>
        </div>
      </section>
    </div>
    </section>

    <section class="page-view" id="learnPage">
      <div class="learn-hero">
        <div class="learn-kicker"><span data-i18n="learnKicker">CẨM NANG AN TOÀN SỐ</span></div>
        <h2 data-i18n="learnTitle">Nhận diện chiêu trò. Bảo vệ chính mình.</h2>
        <p data-i18n="learnIntro">
          Spam và lừa đảo thường lợi dụng sự tin tưởng, cảm giác khẩn cấp hoặc lời hứa hấp dẫn để khiến người nhận hành động vội vàng. Hiểu cách chúng tác động giúp bạn có thêm thời gian dừng lại và xác minh.
        </p>
      </div>

      <section class="learn-section">
        <div class="learn-section-heading">
          <h3 data-i18n="harmTitle">Tác hại có thể xảy ra</h3>
          <p data-i18n="harmSubtitle">Nạn nhân không đáng bị trách móc. Những thủ đoạn này được thiết kế để gây áp lực và đánh lạc hướng.</p>
        </div>
        <div class="learn-cards">
          <article class="learn-card">
            <div class="learn-card-icon">⌁</div>
            <h4 data-i18n="harmMoneyTitle">Thiệt hại tài chính</h4>
            <p data-i18n="harmMoneyText">Có thể mất tiền, bị phát sinh giao dịch trái phép hoặc phải mất thời gian xử lý hậu quả.</p>
          </article>
          <article class="learn-card">
            <div class="learn-card-icon">▣</div>
            <h4 data-i18n="harmIdentityTitle">Lộ thông tin và mất quyền truy cập</h4>
            <p data-i18n="harmIdentityText">Mật khẩu, mã xác thực hay dữ liệu cá nhân bị lộ có thể dẫn đến chiếm tài khoản hoặc giả mạo danh tính.</p>
          </article>
          <article class="learn-card">
            <div class="learn-card-icon">♡</div>
            <h4 data-i18n="harmWellbeingTitle">Ảnh hưởng tinh thần và quan hệ</h4>
            <p data-i18n="harmWellbeingText">Lo lắng, xấu hổ và mất niềm tin có thể kéo dài; kẻ gian cũng có thể mạo danh để nhắm tới người thân.</p>
          </article>
        </div>
      </section>

      <section class="learn-section">
        <div class="learn-section-heading">
          <h3 data-i18n="methodTitle">Một kịch bản lừa đảo thường diễn ra thế nào?</h3>
          <p data-i18n="methodSubtitle">Đây là mô tả khái quát để nhận biết dấu hiệu, không phải hướng dẫn thực hiện.</p>
        </div>
        <div class="steps">
          <article class="step-card">
            <h4 data-i18n="stepOneTitle">Tạo lòng tin</h4>
            <p data-i18n="stepOneText">Mạo danh tổ chức quen thuộc, người giao hàng, người thân hoặc một cơ hội có vẻ đáng tin.</p>
          </article>
          <article class="step-card">
            <h4 data-i18n="stepTwoTitle">Gây áp lực</h4>
            <p data-i18n="stepTwoText">Nêu sự cố, thời hạn gấp, nguy cơ mất quyền lợi hoặc phần thưởng sắp hết hạn.</p>
          </article>
          <article class="step-card">
            <h4 data-i18n="stepThreeTitle">Dụ hành động</h4>
            <p data-i18n="stepThreeText">Thúc giục bấm liên kết, quét mã, cung cấp mã xác thực hoặc chuyển tiền.</p>
          </article>
          <article class="step-card">
            <h4 data-i18n="stepFourTitle">Chiếm đoạt hoặc lợi dụng</h4>
            <p data-i18n="stepFourText">Thông tin hay tiền có thể bị sử dụng trái phép; sau đó đối tượng có thể tiếp tục liên hệ.</p>
          </article>
        </div>
      </section>

      <section class="learn-section safety-panel">
        <div>
          <h3 data-i18n="protectTitle">Dừng lại. Kiểm tra. Xác minh.</h3>
          <p data-i18n="protectIntro">Bạn không cần trả lời ngay. Hãy tự tìm kênh liên hệ chính thức thay vì dùng đường dẫn hay số điện thoại trong tin nhắn đáng ngờ.</p>
        </div>
        <ul class="safety-list">
          <li data-i18n="protectOne">Không chia sẻ OTP, PIN, mật khẩu hoặc thông tin thẻ.</li>
          <li data-i18n="protectTwo">Không chuyển tiền chỉ vì tin nhắn thúc ép.</li>
          <li data-i18n="protectThree">Kiểm tra người gửi và địa chỉ website thật kỹ.</li>
          <li data-i18n="protectFour">Gọi tổ chức qua số trên ứng dụng/thẻ hoặc website chính thức.</li>
          <li data-i18n="protectFive">Báo cho ngân hàng/nhà mạng nếu đã lộ thông tin.</li>
          <li data-i18n="protectSix">Lưu bằng chứng và nhờ người tin cậy hỗ trợ.</li>
        </ul>
      </section>
      <p class="learn-note" data-i18n="learnNote">Kết quả AI chỉ mang tính tham khảo, có thể nhầm lẫn. Nếu nghi ngờ, hãy xác minh độc lập với tổ chức liên quan.</p>
    </section>
  </main>

  <script>
    const translations = {
      vi: {
        appTitle: "Bộ phát hiện Spam / Scam bằng AI",
        modelName: "Nhóm 21: Hệ thống AI phát hiện và phân loại tin nhắn Spam/Scam",
        modelNameLogisticRegression: "Logistic Regression • TF-IDF",
        modelNameTfidfMlp: "Multilayer Perceptron • TF-IDF",
        modelNameCnn1d: "CNN 1D • Token + Embedding",
        modelNameLstm: "LSTM • Token + Embedding",
        modelNameBilstm: "BiLSTM • Token + Embedding",
        modelNameLinearSvm: "Linear SVM • TF-IDF",
        modelNameRandomForest: "Random Forest • mBERT + đặc trưng số",
        modelNamePhobert: "PhoBERT-base • Transformer",
        modelNamePhobertMLP: "PhoBERT-base + MLP",
        modelActive: "Mô hình đang hoạt động",
        modelChoice: "Chọn mô hình kiểm tra",
        mnbOption: "MNB • TF-IDF",
        logisticRegressionOption: "Logistic Regression • TF-IDF",
        tfidfMlpOption: "Multilayer Perceptron • TF-IDF",
        cnn1dOption: "CNN 1D • Token + Embedding",
        lstmOption: "LSTM • Token + Embedding",
        bilstmOption: "BiLSTM • Token + Embedding",
        linearSvmOption: "Linear SVM • TF-IDF",
        randomForestOption: "Random Forest • mBERT + đặc trưng số",
        phobertOption: "PhoBERT-base",
        phobertMLPOption: "PhoBERT-base + MLP",
        phobertSpamIndicators: "Dấu hiệu Spam / Scam khớp từ khóa",
        phobertHamIndicators: "Dấu hiệu Ham / hợp lệ khớp từ khóa",
        phobertPhraseMatches: "Cụm từ nghi ngờ Spam / Scam khớp từ khóa",
        phobertExplanation: "Các dấu hiệu và cụm từ này là kết quả dò từ khóa tham khảo, không phải giải thích trực tiếp từ PhoBERT.",
        checkerDescriptionLinearSvm: "Linear SVM phân loại tin nhắn dựa trên TF-IDF và khoảng cách có dấu tới ranh giới quyết định. Điểm này không phải xác suất.",
        checkerDescriptionLogisticRegression: "Logistic Regression phân loại tin nhắn bằng đặc trưng TF-IDF và hiển thị xác suất Spam/Scam.",
        checkerDescriptionTfidfMlp: "MLP học quan hệ phi tuyến từ đặc trưng TF-IDF để phân loại tin nhắn; từ khóa hiển thị là dấu hiệu tham khảo.",
        checkerDescriptionCnn1d: "CNN 1D học mẫu từ và cụm từ từ chuỗi token cùng embedding; từ khóa hiển thị là dấu hiệu tham khảo.",
        checkerDescriptionLstm: "LSTM học mối quan hệ tuần tự giữa các token và embedding trong tin nhắn; từ khóa hiển thị là dấu hiệu tham khảo.",
        checkerDescriptionBilstm: "BiLSTM kết hợp ngữ cảnh theo chiều thuận và chiều ngược trong chuỗi token; từ khóa hiển thị là dấu hiệu tham khảo.",
        checkerDescriptionRandomForest: "Random Forest phân loại embedding mBERT 768 chiều kết hợp 40 đặc trưng số và ngữ cảnh.",
        linearSvmSpamIndicators: "Dấu hiệu Spam / Scam khớp từ khóa tham khảo",
        linearSvmHamIndicators: "Dấu hiệu Ham / hợp lệ khớp từ khóa tham khảo",
        linearSvmExplanation: "Linear SVM kết hợp nhiều đặc trưng TF-IDF để phân loại. Các từ khóa bên trên chỉ là dấu hiệu tham khảo, không phải giải thích trực tiếp của mô hình.",
        linearSvmScoreTitle: "Điểm quyết định Linear SVM",
        linearSvmScoreLabel: "Điểm quyết định (không phải xác suất)",
        linearSvmHamScale: "Ham",
        linearSvmBoundaryScale: "Ranh giới (0)",
        linearSvmSpamScale: "Spam / Scam",
        language: "Ngôn ngữ",
        navDetector: "Kiểm tra tin nhắn",
        navLearn: "Nhận biết & phòng tránh",
        learnKicker: "CẨM NANG AN TOÀN SỐ",
        learnTitle: "Nhận diện chiêu trò. Bảo vệ chính mình.",
        learnIntro: "Spam và lừa đảo thường lợi dụng sự tin tưởng, cảm giác khẩn cấp hoặc lời hứa hấp dẫn để khiến người nhận hành động vội vàng. Hiểu cách chúng tác động giúp bạn có thêm thời gian dừng lại và xác minh.",
        harmTitle: "Tác hại có thể xảy ra",
        harmSubtitle: "Nạn nhân không đáng bị trách móc. Những thủ đoạn này được thiết kế để gây áp lực và đánh lạc hướng.",
        harmMoneyTitle: "Thiệt hại tài chính",
        harmMoneyText: "Có thể mất tiền, bị phát sinh giao dịch trái phép hoặc phải mất thời gian xử lý hậu quả.",
        harmIdentityTitle: "Lộ thông tin và mất quyền truy cập",
        harmIdentityText: "Mật khẩu, mã xác thực hay dữ liệu cá nhân bị lộ có thể dẫn đến chiếm tài khoản hoặc giả mạo danh tính.",
        harmWellbeingTitle: "Ảnh hưởng tinh thần và quan hệ",
        harmWellbeingText: "Lo lắng, xấu hổ và mất niềm tin có thể kéo dài; kẻ gian cũng có thể mạo danh để nhắm tới người thân.",
        methodTitle: "Một kịch bản lừa đảo thường diễn ra thế nào?",
        methodSubtitle: "Đây là mô tả khái quát để nhận biết dấu hiệu, không phải hướng dẫn thực hiện.",
        stepOneTitle: "Tạo lòng tin",
        stepOneText: "Mạo danh tổ chức quen thuộc, người giao hàng, người thân hoặc một cơ hội có vẻ đáng tin.",
        stepTwoTitle: "Gây áp lực",
        stepTwoText: "Nêu sự cố, thời hạn gấp, nguy cơ mất quyền lợi hoặc phần thưởng sắp hết hạn.",
        stepThreeTitle: "Dụ hành động",
        stepThreeText: "Thúc giục bấm liên kết, quét mã, cung cấp mã xác thực hoặc chuyển tiền.",
        stepFourTitle: "Chiếm đoạt hoặc lợi dụng",
        stepFourText: "Thông tin hay tiền có thể bị sử dụng trái phép; sau đó đối tượng có thể tiếp tục liên hệ.",
        protectTitle: "Dừng lại. Kiểm tra. Xác minh.",
        protectIntro: "Bạn không cần trả lời ngay. Hãy tự tìm kênh liên hệ chính thức thay vì dùng đường dẫn hay số điện thoại trong tin nhắn đáng ngờ.",
        protectOne: "Không chia sẻ OTP, PIN, mật khẩu hoặc thông tin thẻ.",
        protectTwo: "Không chuyển tiền chỉ vì tin nhắn thúc ép.",
        protectThree: "Kiểm tra người gửi và địa chỉ website thật kỹ.",
        protectFour: "Gọi tổ chức qua số trên ứng dụng/thẻ hoặc website chính thức.",
        protectFive: "Báo cho ngân hàng/nhà mạng nếu đã lộ thông tin.",
        protectSix: "Lưu bằng chứng và nhờ người tin cậy hỗ trợ.",
        learnNote: "Kết quả AI chỉ mang tính tham khảo, có thể nhầm lẫn. Nếu nghi ngờ, hãy xác minh độc lập với tổ chức liên quan.",
        checkerKicker: "BẢO VỆ BẠN TRƯỚC TIN NHẮN ĐÁNG NGỜ",
        checkerHeadline: "Dừng một nhịp. Kiểm tra trước khi phản hồi.",
        checkerDescription: "Phân tích các cụm từ trong nội dung để hỗ trợ nhận diện dấu hiệu Spam/Scam. Không chia sẻ thông tin nhạy cảm chỉ vì một tin nhắn thúc giục.",
        checkerDescriptionPhobert: "PhoBERT đánh giá toàn bộ tin nhắn; các dấu hiệu và cụm từ hiển thị thêm là kết quả dò từ khóa tham khảo.",
        checkerFeatures: "TÍNH NĂNG",
        featurePhrases: "Phân tích cụm từ",
        featureVoice: "Nhập văn bản & giọng nói",
        featureBilingual: "Việt / English",
        messageContent: "Nội dung tin nhắn",
        characters: (value) => `${value} ký tự`,
        messagePlaceholder: "Nhập hoặc dán tin nhắn SMS cần kiểm tra...",
        voiceInput: "Nhập bằng giọng nói",
        voiceHint: "Nhấn micro và nói nội dung tin nhắn",
        voiceListening: "Đang nghe... hãy nói nội dung tin nhắn",
        voiceDone: "Đã chuyển giọng nói thành văn bản",
        voiceUnsupported: "Trình duyệt hiện không hỗ trợ nhận giọng nói. Hãy dùng Chrome hoặc Edge.",
        spamExample: "Ví dụ Spam",
        hamExample: "Ví dụ hợp lệ",
        personalExample: "Tin nhắn cá nhân",
        analyze: "PHÂN TÍCH TIN NHẮN",
        analyzing: "ĐANG PHÂN TÍCH...",
        emptyTitle: "Chưa có kết quả",
        emptyText: "Nhập nội dung tin nhắn và bấm phân tích để xem mức độ khả nghi.",
        emptyInputTitle: "Chưa nhập tin nhắn",
        emptyInputText: "Hãy nhập nội dung SMS hoặc chọn một tin nhắn mẫu.",
        spamLevel: "Mức Spam",
        safe: "An toàn",
        uncertain: "Chưa rõ",
        dangerous: "Rất nguy hiểm",
        ruleBasedConfidence: "Cảnh báo theo mẫu lừa đảo rủi ro cao",
        ruleBasedModelScore: "điểm Random Forest",
        ruleBasedExplanation: "Thông báo khẳng định người nhận đã trúng giải kèm liên kết nhận thưởng hoặc yêu cầu tiền cọc được cảnh báo theo quy tắc an toàn; điểm bên dưới vẫn là điểm gốc của Random Forest.",
        spamLabel: "⚠ SPAM / SCAM",
        hamLabel: "✓ HAM / AN TOÀN",
        uncertainLabel: "◌ CHƯA ĐỦ CĂN CỨ",
        confidence: "độ tin cậy",
        spamIndicators: "Dấu hiệu Spam / Scam",
        hamIndicators: "Dấu hiệu Ham / hợp lệ",
        noSpamIndicator: "Không phát hiện dấu hiệu rủi ro rõ ràng",
        noHamIndicator: "Không phát hiện dấu hiệu hợp lệ rõ ràng",
        noEvidence: "Không có từ/cụm từ mang tính quyết định",
        phobertReviewLabel: "◌ CẦN KIỂM TRA THÊM",
        phobertConflictConfidence: "Kết quả mô hình và dấu hiệu từ khóa chưa thống nhất",
        phobertRuleConflict: "PhoBERT xếp loại hợp lệ nhưng có dấu hiệu từ khóa Spam/Scam. Hãy xem lại nội dung và xác minh độc lập.",
        threshold: "Ngưỡng quyết định",
        insufficientEvidence: "Chưa tìm thấy cụm từ nhiều tiếng phù hợp",
        insufficientWarning: "Chưa đủ căn cứ để kết luận Spam hoặc Ham. Hãy bổ sung thêm ngữ cảnh tin nhắn.",
        spamWarningTitle: "Cảnh báo: Có dấu hiệu Spam / lừa đảo",
        spamAdvice: [
          "Không nhấn vào liên kết, mở tệp đính kèm hoặc quét mã QR trong tin nhắn.",
          "Không cung cấp OTP, mã PIN, mật khẩu hoặc thông tin tài khoản/thẻ.",
          "Không chuyển tiền hoặc nộp phí theo yêu cầu trong tin nhắn.",
          "Tự xác minh qua ứng dụng, website hoặc số tổng đài chính thức; không dùng thông tin liên hệ trong tin nhắn.",
          "Nếu đã cung cấp thông tin hoặc chuyển tiền, liên hệ ngân hàng/đơn vị liên quan qua kênh chính thức ngay."
        ],
        hamWarningTitle: "Chưa phát hiện dấu hiệu Spam nổi bật",
        hamAdvice: "Đây là kết quả tự động, không đảm bảo tin nhắn an toàn. Vẫn cần thận trọng với yêu cầu cung cấp mã, thông tin cá nhân hoặc chuyển tiền.",
        uncertainAdvice: "Tạm thời không nhấn liên kết hay cung cấp thông tin nhạy cảm. Hãy kiểm tra người gửi và xác minh qua kênh chính thức.",
        errorTitle: "Lỗi phân tích",
        micTitle: "Chuyển giọng nói thành tin nhắn",
        micStart: "Bắt đầu ghi giọng nói",
        micStop: "Dừng ghi giọng nói",
        uploadAudio: "Tải file âm thanh",
        noAudioFile: "Chưa chọn file",
        transcribing: "Đang chuyển giọng nói thành văn bản...",
        audioReady: "Đã chuyển file âm thanh thành văn bản",
        audioError: "Không thể đọc file âm thanh",
        invalidAudio: "Vui lòng chọn file WAV, MP3, M4A, FLAC hoặc OGG"
      },
      en: {
        appTitle: "AI Spam / Scam Detector",
        modelName: "Multinomial Naive Bayes • TF-IDF",
        modelNameLogisticRegression: "Logistic Regression • TF-IDF",
        modelNameTfidfMlp: "Multilayer Perceptron • TF-IDF",
        modelNameCnn1d: "1D CNN • Tokens + Embeddings",
        modelNameLstm: "LSTM • Tokens + Embeddings",
        modelNameBilstm: "BiLSTM • Tokens + Embeddings",
        modelNameLinearSvm: "Linear SVM • TF-IDF",
        modelNameRandomForest: "Random Forest • mBERT + numeric features",
        modelNamePhobert: "PhoBERT-base • Transformer",
        modelNamePhobertMLP: "PhoBERT-base + MLP",
        modelActive: "Model is running",
        modelChoice: "Choose detection model",
        mnbOption: "MNB • TF-IDF",
        logisticRegressionOption: "Logistic Regression • TF-IDF",
        tfidfMlpOption: "Multilayer Perceptron • TF-IDF",
        cnn1dOption: "1D CNN • Tokens + Embeddings",
        lstmOption: "LSTM • Tokens + Embeddings",
        bilstmOption: "BiLSTM • Tokens + Embeddings",
        linearSvmOption: "Linear SVM • TF-IDF",
        randomForestOption: "Random Forest • mBERT + numeric features",
        phobertOption: "PhoBERT-base",
        phobertMLPOption: "PhoBERT-base + MLP",
        phobertSpamIndicators: "Spam / scam keyword matches",
        phobertHamIndicators: "Legitimate-message keyword matches",
        phobertPhraseMatches: "Spam / scam phrase matches",
        phobertExplanation: "These are reference keyword matches, not direct explanations produced by PhoBERT.",
        checkerDescriptionLinearSvm: "Linear SVM classifies messages using TF-IDF and the signed distance from its decision boundary. This score is not a probability.",
        checkerDescriptionLogisticRegression: "Logistic Regression classifies messages using TF-IDF features and reports a Spam/Scam probability.",
        checkerDescriptionTfidfMlp: "MLP learns nonlinear relationships from TF-IDF features to classify messages; displayed keywords are reference indicators.",
        checkerDescriptionCnn1d: "The 1D CNN learns word and phrase patterns from token sequences and embeddings; displayed keywords are reference indicators.",
        checkerDescriptionLstm: "The LSTM learns sequential relationships between message tokens and embeddings; displayed keywords are reference indicators.",
        checkerDescriptionBilstm: "The BiLSTM combines context in both forward and reverse token order; displayed keywords are reference indicators.",
        checkerDescriptionRandomForest: "Random Forest classifies the 768-dimensional mBERT embedding combined with 40 numeric and contextual features.",
        linearSvmSpamIndicators: "Reference spam / scam keyword matches",
        linearSvmHamIndicators: "Reference legitimate-message keyword matches",
        linearSvmExplanation: "Linear SVM combines multiple TF-IDF features to classify the message. The keywords above are reference indicators, not direct model explanations.",
        linearSvmScoreTitle: "Linear SVM decision score",
        linearSvmScoreLabel: "Decision score (not a probability)",
        linearSvmHamScale: "Ham",
        linearSvmBoundaryScale: "Boundary (0)",
        linearSvmSpamScale: "Spam / Scam",
        language: "Language",
        navDetector: "Check a message",
        navLearn: "Learn & stay safe",
        learnKicker: "DIGITAL SAFETY GUIDE",
        learnTitle: "Spot the tactics. Protect yourself.",
        learnIntro: "Spam and scams often exploit trust, urgency, or appealing promises to push people into acting quickly. Understanding these tactics gives you time to pause and verify.",
        harmTitle: "Potential consequences",
        harmSubtitle: "People who are targeted are not to blame. These tactics are designed to create pressure and distract.",
        harmMoneyTitle: "Financial loss",
        harmMoneyText: "A person may lose money, face unauthorized transactions, or spend time resolving the aftermath.",
        harmIdentityTitle: "Exposed information and account access",
        harmIdentityText: "Leaked passwords, verification codes, or personal data can lead to account takeover or identity misuse.",
        harmWellbeingTitle: "Emotional and social impact",
        harmWellbeingText: "Anxiety, shame, and loss of trust can linger; scammers may also impersonate someone to target their contacts.",
        methodTitle: "How does a scam commonly unfold?",
        methodSubtitle: "This is a high-level overview to help recognize warning signs, not instructions for carrying out a scam.",
        stepOneTitle: "Build trust",
        stepOneText: "Impersonate a familiar organization, delivery service, relative, or seemingly credible opportunity.",
        stepTwoTitle: "Create pressure",
        stepTwoText: "Claim there is a problem, a tight deadline, a risk of losing access, or a soon-to-expire reward.",
        stepThreeTitle: "Prompt an action",
        stepThreeText: "Push someone to click a link, scan a code, share a verification code, or send money.",
        stepFourTitle: "Steal or misuse",
        stepFourText: "Information or money may be misused, and the person may be contacted again afterward.",
        protectTitle: "Pause. Check. Verify.",
        protectIntro: "You do not have to reply immediately. Find an official contact channel yourself instead of using links or phone numbers in a suspicious message.",
        protectOne: "Never share OTPs, PINs, passwords, or card details.",
        protectTwo: "Do not transfer money because a message pressures you.",
        protectThree: "Carefully check the sender and website address.",
        protectFour: "Contact the organization using its official app, card, or website.",
        protectFive: "Notify your bank or mobile provider if information was exposed.",
        protectSix: "Save evidence and ask someone you trust for help.",
        learnNote: "AI results are advisory and may be incorrect. If in doubt, verify independently with the relevant organization.",
        checkerKicker: "A SAFER WAY TO CHECK SUSPICIOUS MESSAGES",
        checkerHeadline: "Pause for a moment. Check before you respond.",
        checkerDescription: "Analyze phrases in a message to help identify possible spam or scam signals. Never share sensitive information just because a message pressures you.",
        checkerDescriptionPhobert: "PhoBERT evaluates the full message; the additional indicators and phrases shown are reference keyword matches.",
        checkerFeatures: "FEATURES",
        featurePhrases: "Phrase analysis",
        featureVoice: "Text & voice input",
        featureBilingual: "English / Vietnamese",
        messageContent: "Message content",
        characters: (value) => `${value} characters`,
        messagePlaceholder: "Enter or paste the SMS message to check...",
        voiceInput: "Voice input",
        voiceHint: "Press the mic and speak the message",
        voiceListening: "Listening... speak the message",
        voiceDone: "Voice converted to text",
        voiceUnsupported: "Speech recognition is not supported. Please use Chrome or Edge.",
        spamExample: "Spam example",
        hamExample: "Legitimate example",
        personalExample: "Personal message",
        analyze: "ANALYZE MESSAGE",
        analyzing: "ANALYZING...",
        emptyTitle: "No result yet",
        emptyText: "Enter a message and analyze it to view the risk level.",
        emptyInputTitle: "No message entered",
        emptyInputText: "Enter SMS content or select a sample message.",
        spamLevel: "Spam Level",
        safe: "Safe",
        uncertain: "Uncertain",
        dangerous: "Very risky",
        ruleBasedConfidence: "High-risk scam pattern detected",
        ruleBasedModelScore: "Random Forest score",
        ruleBasedExplanation: "A message claiming the recipient has won and linking to a claim page, or requesting a deposit to claim a prize, is flagged by a safety rule; the score below remains the raw Random Forest score.",
        spamLabel: "⚠ SPAM / SCAM",
        hamLabel: "✓ HAM / LEGITIMATE",
        uncertainLabel: "◌ INSUFFICIENT EVIDENCE",
        confidence: "confidence",
        spamIndicators: "Spam / Scam indicators",
        hamIndicators: "Ham / legitimate indicators",
        noSpamIndicator: "No clear risk indicators detected",
        noHamIndicator: "No clear legitimate indicators detected",
        noEvidence: "No decisive words or phrases found",
        phobertReviewLabel: "◌ REVIEW RECOMMENDED",
        phobertConflictConfidence: "Model prediction conflicts with keyword indicators",
        phobertRuleConflict: "PhoBERT classified the message as legitimate, but spam/scam keywords matched. Review the message and verify independently.",
        threshold: "Decision threshold",
        insufficientEvidence: "No matching multi-word phrase was found",
        insufficientWarning: "There is not enough evidence to classify this as spam or legitimate. Please provide more message context.",
        spamWarningTitle: "Warning: Possible spam or scam",
        spamAdvice: [
          "Do not click links, open attachments, or scan QR codes in the message.",
          "Never share OTPs, PINs, passwords, or account/card details.",
          "Do not transfer money or pay fees requested in the message.",
          "Verify independently using the official app, website, or phone number; do not use contact details from the message.",
          "If you already shared details or sent money, contact your bank or provider through an official channel immediately."
        ],
        hamWarningTitle: "No prominent spam indicators found",
        hamAdvice: "This automated result does not guarantee that the message is safe. Be cautious with requests for codes, personal information, or money.",
        uncertainAdvice: "For now, do not click links or share sensitive information. Check the sender and verify through an official channel.",
        errorTitle: "Analysis error",
        micTitle: "Convert voice into a message",
        micStart: "Start voice recording",
        micStop: "Stop voice recording",
        uploadAudio: "Upload audio file",
        noAudioFile: "No file selected",
        transcribing: "Converting audio to text...",
        audioReady: "Audio converted to text",
        audioError: "Could not read the audio file",
        invalidAudio: "Please select a WAV, MP3, M4A, FLAC or OGG file"
      }
    };

    let currentLanguage = localStorage.getItem("mnb-language") || "vi";

    const indicatorTranslations = {
      vi: {
        "yeu cau truy cap lien ket": "Yêu cầu truy cập liên kết",
        "canh bao khoa tai khoan": "Cảnh báo khóa tài khoản",
        "yeu cau gui thong tin/otp": "Yêu cầu cung cấp thông tin hoặc OTP",
        "thuong/phan thuong va uy don": "Thưởng, trúng thưởng hoặc yêu cầu nộp phí",
        "co quan gia mao": "Giả danh cơ quan hoặc tổ chức",
        "xac nhan giao dich hop le": "Xác nhận giao dịch hợp lệ",
        "thong tin don hang": "Thông tin đơn hàng",
        "hoi han ca nhan": "Trao đổi cá nhân",
        "khong yeu cau hanh dong nguy co": "Không yêu cầu hành động rủi ro"
      },
      en: {
        "yeu cau truy cap lien ket": "Requests to open a link",
        "canh bao khoa tai khoan": "Account-lock warning",
        "yeu cau gui thong tin/otp": "Requests for personal information or OTP",
        "thuong/phan thuong va uy don": "Prize, refund or fee request",
        "co quan gia mao": "Impersonating an authority",
        "xac nhan giao dich hop le": "Legitimate transaction confirmation",
        "thong tin don hang": "Delivery or order information",
        "hoi han ca nhan": "Personal conversation",
        "khong yeu cau hanh dong nguy co": "No risky action requested"
      }
    };

    function translateEvidence(items) {
      if (!items) return [];
      return items.map(item =>
        indicatorTranslations[currentLanguage][item] || item
      );
    }

    function applyLanguage(language) {
      currentLanguage = language;
      document.documentElement.lang = language === "vi" ? "vi" : "en";
      localStorage.setItem("mnb-language", language);
      const dictionary = translations[language];

      document.querySelectorAll("[data-i18n]").forEach(element => {
        const key = element.dataset.i18n;
        if (typeof dictionary[key] === "string") {
          element.textContent = dictionary[key];
        }
      });

      document.querySelectorAll("[data-i18n-placeholder]").forEach(element => {
        element.placeholder =
          dictionary[element.dataset.i18nPlaceholder];
      });

      micBtn.title = dictionary.micTitle;
      micBtn.setAttribute("aria-label", dictionary.micStart);
      updateCharacterCount();
    }

    const input = document.getElementById("messageInput");
    const charCount = document.getElementById("charCount");
    const analyzeBtn = document.getElementById("analyzeBtn");
    const emptyState = document.getElementById("emptyState");
    const resultState = document.getElementById("resultState");
    const resultSections = document.getElementById("resultSections");
    const micBtn = document.getElementById("micBtn");
    const voiceStatus = document.getElementById("voiceStatus");
    const languageSelect = document.getElementById("languageSelect");
    const modelSelect = document.getElementById("modelSelect");
    const modelName = document.getElementById("modelName");
    const checkerDescription = document.getElementById("checkerDescription");
    const riskMeterTitle = document.getElementById("riskMeterTitle");
    const riskScaleLabels = document.querySelectorAll("#riskScale span");

    function updateModelDisplay() {
      const dictionary = translations[currentLanguage];
      const isLinearSvm = modelSelect.value === "linear_svm";
      const isLogisticRegression =
        modelSelect.value === "logistic_regression";
      const isTfidfMlp = modelSelect.value === "tfidf_mlp";
      const isCnn1d = modelSelect.value === "cnn_1d";
      const isLstm = modelSelect.value === "lstm";
      const isBilstm = modelSelect.value === "bilstm";
      const isRandomForest = modelSelect.value === "random_forest";
      const isPhoBertMLP = modelSelect.value === "phobert_mlp";
      const isPhoBert = modelSelect.value === "phobert";
      const isTransformerModel = isPhoBert || isPhoBertMLP;
      modelName.textContent = isLinearSvm
        ? dictionary.modelNameLinearSvm
        : isLogisticRegression
          ? dictionary.modelNameLogisticRegression
        : isTfidfMlp
          ? dictionary.modelNameTfidfMlp
        : isCnn1d
          ? dictionary.modelNameCnn1d
        : isLstm
          ? dictionary.modelNameLstm
        : isBilstm
          ? dictionary.modelNameBilstm
        : isRandomForest
          ? dictionary.modelNameRandomForest
        : isPhoBertMLP
          ? dictionary.modelNamePhobertMLP
          : isPhoBert
            ? dictionary.modelNamePhobert
            : dictionary.modelName;
      checkerDescription.textContent = isLinearSvm
        ? dictionary.checkerDescriptionLinearSvm
        : isLogisticRegression
          ? dictionary.checkerDescriptionLogisticRegression
        : isTfidfMlp
          ? dictionary.checkerDescriptionTfidfMlp
        : isCnn1d
          ? dictionary.checkerDescriptionCnn1d
        : isLstm
          ? dictionary.checkerDescriptionLstm
        : isBilstm
          ? dictionary.checkerDescriptionBilstm
        : isRandomForest
          ? dictionary.checkerDescriptionRandomForest
        : isTransformerModel
          ? dictionary.checkerDescriptionPhobert
          : dictionary.checkerDescription;
      riskMeterTitle.textContent = isLinearSvm
        ? dictionary.linearSvmScoreTitle
        : dictionary.spamLevel;
      const riskLabels = isLinearSvm
        ? [
            dictionary.linearSvmHamScale,
            dictionary.linearSvmBoundaryScale,
            dictionary.linearSvmSpamScale,
          ]
        : [dictionary.safe, dictionary.uncertain, dictionary.dangerous];
      riskScaleLabels.forEach((label, index) => {
        label.textContent = riskLabels[index];
      });
    }

    function updateCharacterCount() {
      const value = input.value.length.toLocaleString(
        currentLanguage === "vi" ? "vi-VN" : "en-US"
      );
      charCount.textContent = translations[currentLanguage].characters(value);
    }

    languageSelect.value = currentLanguage;
    languageSelect.addEventListener("change", event => {
      applyLanguage(event.target.value);
      updateModelDisplay();
      if (recognition) {
        recognition.lang =
          event.target.value === "vi" ? "vi-VN" : "en-US";
      }
    });
    modelSelect.addEventListener("change", updateModelDisplay);
    applyLanguage(currentLanguage);
    updateModelDisplay();

    document.querySelectorAll(".nav-btn").forEach(button => {
      button.addEventListener("click", () => {
        const targetId = button.dataset.pageTarget;
        document.querySelectorAll(".nav-btn").forEach(navButton => {
          navButton.classList.toggle("active", navButton === button);
        });
        document.querySelectorAll(".page-view").forEach(page => {
          page.classList.toggle("active", page.id === targetId);
        });
        window.scrollTo({ top: 0, behavior: "smooth" });
      });
    });

    input.addEventListener("input", updateCharacterCount);

    document.querySelectorAll(".example").forEach(button => {
      button.addEventListener("click", () => {
        input.value = button.dataset.text;
        updateCharacterCount();
        input.focus();
      });
    });

    const SpeechRecognition =
      window.SpeechRecognition || window.webkitSpeechRecognition;
    let recognition = null;

    if (SpeechRecognition) {
      recognition = new SpeechRecognition();
      recognition.lang = "vi-VN";
      recognition.continuous = true;
      recognition.interimResults = true;

      let transcriptBeforeRecognition = "";
      let finalTranscript = "";

      micBtn.addEventListener("click", () => {
        if (micBtn.classList.contains("listening")) {
          recognition.stop();
          return;
        }

        transcriptBeforeRecognition = input.value.trim();
        finalTranscript = "";
        try {
          recognition.start();
        } catch (_) {
          voiceStatus.textContent =
            currentLanguage === "vi"
              ? "Micro đang được sử dụng. Vui lòng thử lại."
              : "The microphone is busy. Please try again.";
        }
      });

      recognition.onstart = () => {
        micBtn.classList.add("listening");
        micBtn.textContent = "■";
        micBtn.setAttribute(
          "aria-label",
          translations[currentLanguage].micStop
        );
        voiceStatus.textContent =
          translations[currentLanguage].voiceListening;
        voiceStatus.classList.add("live");
      };

      recognition.onresult = event => {
        let interimText = "";

        for (let index = event.resultIndex; index < event.results.length; index++) {
          const transcript = event.results[index][0].transcript;
          if (event.results[index].isFinal) {
            finalTranscript += transcript + " ";
          } else {
            interimText += transcript;
          }
        }

        const prefix = transcriptBeforeRecognition
          ? transcriptBeforeRecognition + " "
          : "";
        input.value = (prefix + finalTranscript + interimText).trim();
        updateCharacterCount();
      };

      recognition.onerror = event => {
        micBtn.classList.remove("listening");
        micBtn.textContent = "🎙";
        micBtn.setAttribute(
          "aria-label",
          translations[currentLanguage].micStart
        );
        voiceStatus.classList.remove("live");

        const errorsVi = {
          "not-allowed": "Trình duyệt đã từ chối quyền truy cập micro",
          "no-speech": "Không nghe thấy giọng nói. Vui lòng thử lại",
          "audio-capture": "Không tìm thấy micro",
          "network": "Chức năng nhận giọng nói đang gặp lỗi mạng"
        };
        const errorsEn = {
          "not-allowed": "Microphone permission was denied",
          "no-speech": "No speech detected. Please try again",
          "audio-capture": "No microphone was found",
          "network": "Speech recognition encountered a network error"
        };
        const errors =
          currentLanguage === "vi" ? errorsVi : errorsEn;
        voiceStatus.textContent =
          errors[event.error] ||
          (currentLanguage === "vi"
            ? "Không thể nhận giọng nói"
            : "Speech recognition failed");
      };

      recognition.onend = () => {
        micBtn.classList.remove("listening");
        micBtn.textContent = "🎙";
        micBtn.setAttribute(
          "aria-label",
          translations[currentLanguage].micStart
        );
        voiceStatus.classList.remove("live");
        voiceStatus.textContent =
          input.value.trim()
            ? translations[currentLanguage].voiceDone
            : translations[currentLanguage].voiceHint;
      };
    } else {
      micBtn.addEventListener("click", () => {
        voiceStatus.textContent =
          translations[currentLanguage].voiceUnsupported;
      });
    }

    const audioFile = document.getElementById("audioFile");
    const audioName = document.getElementById("audioName");

    audioFile.addEventListener("change", async event => {
      const file = event.target.files[0];
      if (!file) return;

      const allowedExtensions = ["wav", "mp3", "m4a", "flac", "ogg"];
      const extension = file.name.split(".").pop().toLowerCase();
      if (!allowedExtensions.includes(extension) && !file.type.startsWith("audio/")) {
        audioName.textContent = translations[currentLanguage].invalidAudio;
        event.target.value = "";
        return;
      }

      audioName.textContent = file.name;
      voiceStatus.textContent =
        translations[currentLanguage].transcribing;
      voiceStatus.classList.add("live");
      micBtn.disabled = true;
      analyzeBtn.disabled = true;

      const form = new FormData();
      form.append("audio", file);
      form.append("lang", currentLanguage);

      try {
        const response = await fetch("/api/transcribe", {
          method: "POST",
          body: form
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Audio error");

        input.value = data.text;
        updateCharacterCount();
        voiceStatus.textContent =
          translations[currentLanguage].audioReady;
      } catch (error) {
        voiceStatus.textContent =
          translations[currentLanguage].audioError +
          ": " + error.message;
      } finally {
        voiceStatus.classList.remove("live");
        micBtn.disabled = false;
        analyzeBtn.disabled = false;
      }
    });

    function chips(items, style) {
      if (!items || items.length === 0) {
        return `<span class="chip neutral">${escapeHtml(
          style === "spam"
            ? translations[currentLanguage].noSpamIndicator
            : style === "ham"
              ? translations[currentLanguage].noHamIndicator
              : translations[currentLanguage].noEvidence
        )}</span>`;
      }
      const translatedItems =
        style === "neutral" ? items : translateEvidence(items);
      return translatedItems.map(item =>
        `<span class="chip ${style}">${escapeHtml(item)}</span>`
      ).join("");
    }

    function escapeHtml(text) {
      const div = document.createElement("div");
      div.textContent = text;
      return div.innerHTML;
    }

    async function analyze() {
      const message = input.value.trim();
      if (!message) {
        input.focus();
        const dictionary = translations[currentLanguage];
        emptyState.innerHTML =
          `<div><div class="empty-icon">!</div><h3>${dictionary.emptyInputTitle}</h3>` +
          `<p>${dictionary.emptyInputText}</p></div>`;
        emptyState.style.display = "grid";
        resultState.style.display = "none";
        return;
      }

      analyzeBtn.disabled = true;
      analyzeBtn.textContent = translations[currentLanguage].analyzing;

      try {
        const response = await fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            message,
            lang: currentLanguage,
            model: modelSelect.value
          })
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Không thể phân tích");

        emptyState.style.display = "none";
        resultState.style.display = "block";

        const isLinearSvm = data.model === "linear_svm";
        const spamPercent = isLinearSvm
          ? null
          : data.spam_probability * 100;
        const decisionScore = isLinearSvm
          ? Number(data.decision_score)
          : null;
        const decisionThreshold = isLinearSvm
          ? Number(data.decision_threshold)
          : null;
        if (
          isLinearSvm &&
          (!Number.isFinite(decisionScore) ||
            !Number.isFinite(decisionThreshold))
        ) {
          throw new Error("Linear SVM returned an invalid decision score.");
        }
        const isUncertain = !data.evidence_sufficient;
        const isSpam = data.predicted_label === 1;
        const isRuleOverride = data.rule_based_override === true;
        const isTransformerModel =
          data.model === "phobert" || data.model === "phobert_mlp";
        const isRuleConflict =
          isTransformerModel &&
          !isSpam &&
          data.spam_indicators.length > 0;
        const classification = document.getElementById("classification");

        classification.className =
          `classification ${isUncertain || isRuleConflict ? "uncertain" : isSpam ? "spam" : "ham"}`;
        const dictionary = translations[currentLanguage];
        classification.innerHTML =
          isRuleConflict
            ? dictionary.phobertReviewLabel
            : isUncertain
              ? dictionary.uncertainLabel
            : isSpam ? dictionary.spamLabel : dictionary.hamLabel;
        document.getElementById("confidence").textContent =
          isLinearSvm
            ? `${dictionary.linearSvmScoreLabel}: ${decisionScore.toFixed(3)}`
            : isRuleOverride
              ? dictionary.ruleBasedConfidence
            : isRuleConflict
              ? dictionary.phobertConflictConfidence
              : isUncertain
                ? dictionary.insufficientEvidence
                : `${Math.max(spamPercent, 100 - spamPercent).toFixed(1)}% ${dictionary.confidence}`;
        document.getElementById("probability").textContent =
          isLinearSvm
            ? decisionScore.toFixed(3)
            : isRuleOverride
              ? `${spamPercent.toFixed(1)}% ${dictionary.ruleBasedModelScore}`
            : isUncertain ? "—" : `${spamPercent.toFixed(1)}%`;
        if (isLinearSvm) {
          riskScaleLabels[1].textContent =
            `${dictionary.linearSvmBoundaryScale} (${decisionThreshold.toFixed(3)})`;
        }

        document.getElementById("riskMarker").style.left = isUncertain
          ? "50%"
          : isLinearSvm
            ? `${50 + 49 * Math.tanh(decisionScore - decisionThreshold)}%`
            : `${Math.max(1, Math.min(99, spamPercent))}%`;

        const spamIndicatorsTitle = isLinearSvm
          ? dictionary.linearSvmSpamIndicators
          : isTransformerModel
            ? dictionary.phobertSpamIndicators
            : dictionary.spamIndicators;
        const hamIndicatorsTitle = isLinearSvm
          ? dictionary.linearSvmHamIndicators
          : isTransformerModel
            ? dictionary.phobertHamIndicators
            : dictionary.hamIndicators;
        const evidenceTitle = isTransformerModel
          ? dictionary.phobertPhraseMatches
          : currentLanguage === "vi"
            ? (isUncertain
                ? "Cụm từ đã được mô hình phân tích"
                : isSpam ? "Cụm từ nghi ngờ Spam / Scam" : "Cụm từ nghiêng về tin hợp lệ")
            : (isUncertain
                ? "Phrases analyzed by the model"
                : isSpam ? "Phrases suggesting Spam / Scam" : "Phrases suggesting legitimate");
        const modelEvidenceSection = isLinearSvm
          ? `<div class="section">
              <p class="model-explanation">${escapeHtml(dictionary.linearSvmExplanation)}</p>
            </div>`
          : `<div class="section">
              <div class="section-title">${escapeHtml(evidenceTitle)}</div>
              <div class="chips">${chips(data.model_evidence, "neutral")}</div>
              ${isTransformerModel
                ? `<p class="model-explanation">${escapeHtml(dictionary.phobertExplanation)}</p>`
                : ""}
            </div>`;
        resultSections.innerHTML = `
          <div class="section">
            <div class="section-title">${spamIndicatorsTitle}</div>
            <div class="chips">${chips(data.spam_indicators, "spam")}</div>
          </div>
          <div class="section">
            <div class="section-title">${hamIndicatorsTitle}</div>
            <div class="chips">${chips(data.ham_indicators, "ham")}</div>
          </div>
          ${modelEvidenceSection}
          ${isRuleOverride
            ? `<div class="section"><p class="model-explanation">${escapeHtml(dictionary.ruleBasedExplanation)}</p></div>`
            : ""}`;

        const warning = document.getElementById("warning");
        if (isSpam) {
          warning.className = "warning spam-warning";
          warning.innerHTML = `
            <span class="warning-icon" aria-hidden="true">⚠</span>
            <div class="warning-content">
              <strong class="warning-title">${dictionary.spamWarningTitle}</strong>
              <ul>${dictionary.spamAdvice.map(
                advice => `<li>${escapeHtml(advice)}</li>`
              ).join("")}</ul>
              ${isLinearSvm
                ? ""
                : `<small class="warning-threshold">${dictionary.threshold}: ${(data.threshold * 100).toFixed(1)}%.</small>`}
            </div>`;
        } else if (isRuleConflict) {
          warning.className = "warning uncertain-warning";
          warning.innerHTML = `
            <span class="warning-icon" aria-hidden="true">!</span>
            <div class="warning-content">
              <strong class="warning-title">${dictionary.phobertReviewLabel}</strong>
              <span>${dictionary.phobertRuleConflict}</span>
            </div>`;
        } else if (isUncertain) {
          warning.className = "warning uncertain-warning";
          warning.innerHTML = `
            <span class="warning-icon" aria-hidden="true">!</span>
            <div class="warning-content">
              <strong class="warning-title">${dictionary.insufficientEvidence}</strong>
              <span>${dictionary.uncertainAdvice}</span>
            </div>`;
        } else {
          warning.className = "warning ham-warning";
          warning.innerHTML = `
            <span class="warning-icon" aria-hidden="true">✓</span>
            <div class="warning-content">
              <strong class="warning-title">${dictionary.hamWarningTitle}</strong>
              <span>${dictionary.hamAdvice}</span>
              ${isLinearSvm
                ? ""
                : `<small class="warning-threshold">${dictionary.threshold}: ${(data.threshold * 100).toFixed(1)}%.</small>`}
            </div>`;
        }
      } catch (error) {
        emptyState.style.display = "grid";
        emptyState.innerHTML =
          `<div><div class="empty-icon">!</div><h3>${translations[currentLanguage].errorTitle}</h3>` +
          `<p class="error">${escapeHtml(error.message)}</p></div>`;
        resultState.style.display = "none";
      } finally {
        analyzeBtn.disabled = false;
        analyzeBtn.textContent = translations[currentLanguage].analyze;
      }
    }

    analyzeBtn.addEventListener("click", analyze);
    input.addEventListener("keydown", event => {
      if ((event.ctrlKey || event.metaKey) && event.key === "Enter") analyze();
    });
  </script>
</body>
</html>
"""


class SpamAppHandler(BaseHTTPRequestHandler):
    server_version = "SpamDetector/1.0"

    def send_json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("", "/", "/index.html"):
            body = HTML_TEMPLATE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return

        self.send_json(
            HTTPStatus.NOT_FOUND,
            {"error": "Không tìm thấy trang"},
        )

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/transcribe":
            try:
                content_length = int(
                    self.headers.get("Content-Length", "0")
                )
                body = self.rfile.read(content_length)
                content_type = self.headers.get("Content-Type", "")
                mime_message = BytesParser(
                    policy=policy.default
                ).parsebytes(
                    b"Content-Type: "
                    + content_type.encode("ascii")
                    + b"\r\nMIME-Version: 1.0\r\n\r\n"
                    + body
                )

                audio_filename = None
                audio_bytes = None
                language_field = "vi"

                for part in mime_message.iter_parts():
                    field_name = part.get_param(
                        "name",
                        header="content-disposition"
                    )
                    if field_name == "audio":
                        audio_filename = part.get_filename()
                        audio_bytes = part.get_payload(decode=True)
                    elif field_name == "lang":
                        language_field = (
                            part.get_payload(decode=True)
                            or b"vi"
                        ).decode("utf-8", errors="ignore")

                if not audio_filename or not audio_bytes:
                    self.send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "No audio file was uploaded"}
                    )
                    return

                suffix = Path(audio_filename).suffix.lower() or ".wav"
                allowed_suffixes = {
                    ".wav", ".mp3", ".m4a", ".flac", ".ogg"
                }
                if suffix not in allowed_suffixes:
                    self.send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "Invalid audio format"}
                    )
                    return

                with tempfile.NamedTemporaryFile(
                    suffix=suffix,
                    delete=False
                ) as audio_file:
                    audio_file.write(audio_bytes)
                    temp_path = Path(audio_file.name)

                try:
                    text = transcribe_audio_file(
                        temp_path,
                        language_field
                    )
                finally:
                    temp_path.unlink(missing_ok=True)

                if not text:
                    self.send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "No speech was detected"}
                    )
                    return

                self.send_json(
                    HTTPStatus.OK,
                    {"text": text}
                )
            except Exception as error:
                self.send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Audio transcription failed: {error}"}
                )
            return

        if path != "/api/predict":
            self.send_json(
                HTTPStatus.NOT_FOUND,
                {"error": "API không tồn tại"},
            )
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(
                self.rfile.read(content_length).decode("utf-8")
            )
            message = payload.get("message", "")
            selected_model = payload.get("model", "mnb")
            if selected_model == "mnb":
                result = predict_message(
                    message,
                    model,
                    vectorizer,
                    threshold,
                    positive_label,
                )
            elif selected_model == "linear_svm":
                result = predict_with_linear_svm(message)
            elif selected_model == "logistic_regression":
                result = predict_with_logistic_regression(message)
            elif selected_model == "tfidf_mlp":
                result = predict_with_tfidf_mlp(message)
            elif selected_model == "cnn_1d":
                result = predict_with_cnn_1d(message)
            elif selected_model == "lstm":
                result = predict_with_lstm(message)
            elif selected_model == "bilstm":
                result = predict_with_bilstm(message)
            elif selected_model == "random_forest":
                result = predict_with_random_forest(message)
            elif selected_model == "phobert":
                result = predict_with_phobert(message)
            elif selected_model == "phobert_mlp":
                result = predict_with_phobert_mlp(message)
            else:
                self.send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Mô hình không hợp lệ"},
                )
                return

            probability = result.get("spam_probability")
            overridden_label, calibrated_probability = apply_risk_override(
                message,
                result.get("predicted_label"),
                probability,
                result,
            )
            if calibrated_probability is not None:
                result["spam_probability"] = round(
                    float(calibrated_probability),
                    6,
                )
            if overridden_label is not None:
                result["predicted_label"] = int(overridden_label)
            result["postprocess_override"] = overridden_label
            ensure_spam_evidence(
                message,
                result.get("predicted_label"),
                result,
            )

            result["model"] = selected_model
            self.send_json(HTTPStatus.OK, result)
        except ValueError as error:
            self.send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": str(error)},
            )
        except Exception as error:
            self.send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": f"Lỗi dự đoán: {error}"},
            )

    def log_message(self, format, *args):
        print(
            f"{self.address_string()} - "
            f"{format % args}"
        )


def main():
    host = "127.0.0.1"
    port = int(os.environ.get("PORT", "8080"))
    server = ThreadingHTTPServer((host, port), SpamAppHandler)
    print("=" * 55)
    print("AI SPAM/SCAM MESSAGE DETECTOR")
    print(f"Mo giao dien tai: http://{host}:{port}")
    print("Nhan Ctrl+C de dung server")
    print("=" * 55)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDa dung server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
