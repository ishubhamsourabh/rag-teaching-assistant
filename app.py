from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from flask import Flask, jsonify, render_template, request, send_from_directory  # noqa: E402
from flask_cors import CORS  # noqa: E402

from src.config import settings  # noqa: E402
from src.engines import engine_report, get_engine, list_chunks  # noqa: E402
from src.index import group_videos  # noqa: E402
from src.llm import ServiceError, embeddings_ready  # noqa: E402
from src.pipeline import answer_question  # noqa: E402
from src.sources import source_for  # noqa: E402

MAX_QUESTION = 1000


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=str(ROOT / "web" / "templates"),
        static_folder=str(ROOT / "web" / "static"),
    )
    app.config["JSON_SORT_KEYS"] = False
    CORS(app)

    # Fail loudly at boot rather than on the first request. The engine decides which
    # corpus backs the app: dense uses the joblib index, lexical uses corpus.json.
    engine = get_engine()
    app.logger.info("retrieval engine ready: %s (%d chunks)", engine.name, len(list_chunks()))

    @app.get("/")
    def home():
        return render_template("index.html")

    @app.post("/ask")
    def ask():
        payload = request.get_json(silent=True) or {}
        question = str(payload.get("query") or payload.get("question") or "").strip()
        history = payload.get("history") or []

        if not question:
            return jsonify({"error": "missing 'query' in JSON body"}), 400
        if len(question) > MAX_QUESTION:
            return jsonify({"error": f"question too long (max {MAX_QUESTION} chars)"}), 413
        if not isinstance(history, list):
            return jsonify({"error": "'history' must be a list"}), 400

        try:
            result = answer_question(question, history)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except ServiceError as exc:
            app.logger.warning("service error: %s", exc)
            status = 503
            return jsonify({"error": str(exc), "service": exc.service}), status
        except Exception as exc:  # noqa: BLE001 - never leak a traceback to the client
            app.logger.exception("unhandled error in /ask")
            return jsonify({"error": f"internal error: {type(exc).__name__}"}), 500

        return jsonify(result)

    @app.get("/api/videos")
    def videos():
        chunks = list_chunks()
        return jsonify({"videos": group_videos(chunks), "chunks": len(chunks)})

    @app.get("/api/source/<int:video>")
    def source(video: int):
        """Resolve a playable URL for a lecture, cued to a timestamp."""
        try:
            start = float(request.args.get("start", 0))
        except ValueError:
            start = 0.0
        return jsonify(source_for(video, start))

    @app.get("/health")
    def health():
        chunks = list_chunks()
        stats = engine_report()
        return jsonify(
            {
                "status": "ok",
                "index_chunks": len(chunks),
                "retrieval_engine": stats["retrieval_engine"],
                "retrieval_precision_at_1": stats["retrieval_precision_at_1"],
                "embeddings_model": settings.embed_model,
                "embeddings_ready": embeddings_ready(),
                "llm_model": settings.llm_model,
                "llm_configured": bool(settings.llm_api_key),
                "serverless": settings.serverless,
            }
        )

    @app.get("/video/<path:filename>")
    def video(filename):
        # Only bare <n>.mp4 names are servable — blocks path traversal.
        name = Path(filename).name
        if not name.lower().endswith(".mp4"):
            return jsonify({"error": "not a video"}), 404
        if not (settings.videos_dir / name).exists():
            return jsonify({"error": "video file not available on this machine"}), 404
        return send_from_directory(settings.videos_dir, name, conditional=True)

    @app.errorhandler(404)
    def not_found(_):
        return jsonify({"error": "not found"}), 404

    return app


app = create_app()

if __name__ == "__main__":
    print(f"  RAG Teaching Assistant  ->  http://{settings.host}:{settings.port}")
    app.run(host=settings.host, port=settings.port, debug=settings.debug, use_reloader=False)
