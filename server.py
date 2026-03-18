import io
import wave
from flask import Flask, request, jsonify, send_from_directory, Response
from mlx_audio.tts.utils import load_model
import numpy as np

app = Flask(__name__)

MODEL_NAME = "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16"
print(f"Loading model {MODEL_NAME}...")
model = load_model(MODEL_NAME)
print("Model loaded!")

SAMPLE_RATE = 24000


@app.route("/")
def index():
    return send_from_directory(".", "index.html")


@app.route("/tts", methods=["POST"])
def tts():
    data = request.get_json()
    text = data.get("text", "").strip()
    voice = data.get("voice", "Chelsie")
    language = data.get("language", "Chinese")

    if not text:
        return jsonify({"error": "No text provided"}), 400

    # Generate speech
    results = list(model.generate(text=text, voice=voice, language=language))
    audio = results[0].audio

    # Convert to numpy array if needed
    if hasattr(audio, "tolist"):
        audio_np = np.array(audio, dtype=np.float32).flatten()
    else:
        audio_np = np.array(audio, dtype=np.float32).flatten()

    # Convert float32 audio to int16 WAV
    audio_int16 = np.clip(audio_np * 32767, -32768, 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio_int16.tobytes())

    buf.seek(0)
    return Response(buf.read(), mimetype="audio/wav")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5123, debug=False)
