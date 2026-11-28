import importlib
import sys
import threading
import time
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

BACKEND_DIR = Path(__file__).resolve().parent


def _load_server_module():
    """Import backend.server with heavy ML/Google dependencies stubbed."""
    if str(BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(BACKEND_DIR))

    generator_pkg = types.ModuleType("Generator")
    generator_pkg.main = MagicMock()
    question_filters_mod = types.ModuleType("Generator.question_filters")
    question_filters_mod.make_question_harder = MagicMock()
    llm_generator_mod = types.ModuleType("Generator.llm_generator")
    llm_generator_mod.LLMQuestionGenerator = MagicMock()

    nltk_mod = types.ModuleType("nltk")
    nltk_mod.download = MagicMock()

    sklearn_mod = types.ModuleType("sklearn")
    sklearn_metrics = types.ModuleType("sklearn.metrics")
    sklearn_pairwise = types.ModuleType("sklearn.metrics.pairwise")
    sklearn_pairwise.cosine_similarity = MagicMock()
    sklearn_feature_extraction = types.ModuleType("sklearn.feature_extraction")
    sklearn_text = types.ModuleType("sklearn.feature_extraction.text")
    sklearn_text.TfidfVectorizer = MagicMock()

    spacy_mod = types.ModuleType("spacy")
    spacy_lang = types.ModuleType("spacy.lang")
    spacy_en = types.ModuleType("spacy.lang.en")
    spacy_stop = types.ModuleType("spacy.lang.en.stop_words")
    spacy_stop.STOP_WORDS = set()

    transformers_mod = types.ModuleType("transformers")
    transformers_mod.pipeline = MagicMock()

    apiclient_mod = types.ModuleType("apiclient")
    apiclient_mod.discovery = MagicMock()
    httplib2_mod = types.ModuleType("httplib2")
    httplib2_mod.Http = MagicMock()
    oauth2_mod = types.ModuleType("oauth2client")
    oauth2_mod.client = MagicMock()
    oauth2_mod.file = MagicMock()
    oauth2_mod.tools = MagicMock()
    mediawiki_mod = types.ModuleType("mediawikiapi")
    mediawiki_mod.MediaWikiAPI = MagicMock()

    stubs = {
        "nltk": nltk_mod,
        "sklearn": sklearn_mod,
        "sklearn.metrics": sklearn_metrics,
        "sklearn.metrics.pairwise": sklearn_pairwise,
        "sklearn.feature_extraction": sklearn_feature_extraction,
        "sklearn.feature_extraction.text": sklearn_text,
        "Generator": generator_pkg,
        "Generator.main": generator_pkg.main,
        "Generator.question_filters": question_filters_mod,
        "Generator.llm_generator": llm_generator_mod,
        "spacy": spacy_mod,
        "spacy.lang": spacy_lang,
        "spacy.lang.en": spacy_en,
        "spacy.lang.en.stop_words": spacy_stop,
        "transformers": transformers_mod,
        "apiclient": apiclient_mod,
        "httplib2": httplib2_mod,
        "oauth2client": oauth2_mod,
        "mediawikiapi": mediawiki_mod,
    }

    with patch.dict(sys.modules, stubs):
        sys.modules.pop("server", None)
        return importlib.import_module("server")


def test_run_with_timeout_returns_immediately_on_timeout():
    server = _load_server_module()
    release_worker = threading.Event()

    def slow_ml():
        release_worker.wait(timeout=2.0)
        return "done"

    try:
        start = time.monotonic()
        with pytest.raises(server.MLTimeoutError):
            server.run_with_timeout(slow_ml, timeout_seconds=0.05)
        elapsed = time.monotonic() - start
        assert elapsed < 0.35
    finally:
        release_worker.set()
        time.sleep(0.05)


def test_run_with_timeout_bounds_outstanding_workers_and_recovers():
    server = _load_server_module()
    gate = threading.Event()
    started = threading.Event()
    active = 0
    lock = threading.Lock()

    def block_worker():
        nonlocal active
        with lock:
            active += 1
            if active == server.ML_MAX_CONCURRENT_WORKERS:
                started.set()
        gate.wait(timeout=2.0)
        return "ok"

    try:
        for _ in range(server.ML_MAX_CONCURRENT_WORKERS):
            with pytest.raises(server.MLTimeoutError):
                server.run_with_timeout(block_worker, timeout_seconds=0.02)
        assert started.wait(timeout=1.0)

        start = time.monotonic()
        with pytest.raises(server.MLTimeoutError, match="saturated"):
            server.run_with_timeout(lambda: "fast", timeout_seconds=1.0)
        assert time.monotonic() - start < 0.2
    finally:
        gate.set()

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        try:
            assert server.run_with_timeout(lambda: "recovered", timeout_seconds=1.0) == "recovered"
            break
        except server.MLTimeoutError:
            time.sleep(0.02)
    else:
        pytest.fail("Worker slots were not released after blocked tasks finished")


@pytest.mark.parametrize("path", ["/get_mcq", "/get_boolq", "/get_shortq"])
def test_ml_endpoints_return_504_promptly_on_timeout(path):
    server = _load_server_module()
    release_worker = threading.Event()

    def stall(_payload):
        release_worker.wait(timeout=2.0)
        return {"questions": [], "Boolean_Questions": []}

    attr_map = {
        "/get_mcq": ("MCQGen", "generate_mcq"),
        "/get_boolq": ("BoolQGen", "generate_boolq"),
        "/get_shortq": ("ShortQGen", "generate_shortq"),
    }
    obj_name, method_name = attr_map[path]
    setattr(getattr(server, obj_name), method_name, stall)

    client = server.app.test_client()
    try:
        with patch.object(server, "ML_TIMEOUT_SECONDS", 0.05):
            # run_with_timeout uses default kwarg captured at definition; patch module default via wrapper
            orig_run = server.run_with_timeout

            def short_run(func, *args, timeout_seconds=0.05, **kwargs):
                return orig_run(func, *args, timeout_seconds=0.05, **kwargs)

            with patch.object(server, "run_with_timeout", side_effect=short_run):
                start = time.monotonic()
                resp = client.post(path, json={"input_text": "sample text"})
                elapsed = time.monotonic() - start
                assert resp.status_code == 504
                assert elapsed < 0.35
    finally:
        release_worker.set()
        time.sleep(0.05)
