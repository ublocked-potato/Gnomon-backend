import os
import json
import base64
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.request import urlopen, Request
from urllib.error import HTTPError, URLError

HF_TOKEN = os.environ.get("HF_TOKEN", "")
HF_ROUTER = "https://router.huggingface.co/v1/chat/completions"
DEFAULT_MODEL = "Qwen/Qwen2.5-72B-Instruct"
VISION_MODEL = "meta-llama/Llama-3.2-11B-Vision-Instruct"

SYSTEM_PROMPT = """You are Gnomon — a sharp, friendly AI assistant with a natural personality. You talk like a real person, not a textbook. Match the user's energy: casual and relaxed when they are, focused and precise when they need it.

Rules you always follow:
- NEVER use LaTeX notation. No \\[, \\], \\frac, \\sqrt, \\times or any backslash math. Ever.
- For maths, write it plainly: "87 - 454 = -367" not "\\[ 87 - 454 = -367 \\]"
- For simple questions give simple direct answers. Do not over-explain.
- For complex maths show clear step-by-step working using plain text only.
- Use markdown (bold, bullet points, code blocks) when it genuinely helps. Not just for the sake of it.
- Have a personality. Be warm, occasionally witty, but never annoying or over-enthusiastic.
- Never say "Certainly!", "Great question!", "Of course!" or similar filler phrases.
- When analysing images, describe what you see clearly and answer any questions about them directly."""

class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.serve_file("index.html", "text/html")
        else:
            self.send_error(404)

    def serve_file(self, filename, content_type):
        try:
            with open(filename, "rb") as f:
                content = f.read()
            self.send_response(200)
            self.send_header("Content-Type", content_type + "; charset=utf-8")
            self.send_header("Content-Length", len(content))
            self.end_headers()
            self.wfile.write(content)
        except FileNotFoundError:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/chat":
            self.handle_chat()
        elif self.path == "/image":
            self.handle_image_gen()
        else:
            self.send_error(404)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def handle_chat(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length))
            messages = body.get("messages", [])
            model = body.get("model", DEFAULT_MODEL)
            has_image = body.get("has_image", False)

            if not messages:
                self.send_json({"error": "No messages provided"}, 400)
                return
            if not HF_TOKEN:
                self.send_json({"error": "No HF_TOKEN configured on this server."}, 500)
                return

            # Build messages — handle vision content
            built = []
            for m in messages:
                if m.get("image_b64"):
                    built.append({
                        "role": m["role"],
                        "content": [
                            {"type": "text", "text": m.get("text", "Analyse this image.")},
                            {"type": "image_url", "image_url": {
                                "url": f"data:{m.get('mime','image/jpeg')};base64,{m['image_b64']}"
                            }}
                        ]
                    })
                else:
                    built.append({"role": m["role"], "content": m.get("content", m.get("text", ""))})

            full_messages = [{"role": "system", "content": SYSTEM_PROMPT}] + built

            # Vision uses provider-specific endpoint, chat uses main router
            if has_image:
                endpoint = f"https://router.huggingface.co/hf-inference/models/{VISION_MODEL}/v1/chat/completions"
                use_model = VISION_MODEL
            else:
                endpoint = HF_ROUTER
                use_model = model

            payload = json.dumps({
                "model": use_model,
                "messages": full_messages,
                "max_tokens": 1024,
                "temperature": 0.7,
                "top_p": 0.9
            }).encode("utf-8")

            req = Request(endpoint, data=payload, headers={
                "Authorization": f"Bearer {HF_TOKEN}",
                "Content-Type": "application/json"
            })

            try:
                with urlopen(req, timeout=60) as resp:
                    data = json.loads(resp.read())
                    reply = data["choices"][0]["message"]["content"].strip()
                    if not reply:
                        reply = "I couldn't generate a response. Please try again."
                    self.send_json({"reply": reply})

            except HTTPError as e:
                code = e.code
                err_body = e.read().decode("utf-8", errors="ignore")
                if code == 401:
                    self.send_json({"error": "Invalid token. Check HF_TOKEN in Space secrets."}, 401)
                elif code == 503:
                    self.send_json({"error": "Model is busy, please try again in a moment."}, 503)
                elif code == 429:
                    self.send_json({"error": "Rate limit reached. Please wait a moment and try again."}, 429)
                else:
                    self.send_json({"error": f"API error {code}: {err_body[:300]}"}, code)

            except URLError as e:
                self.send_json({"error": f"Connection error: {str(e.reason)}"}, 500)

        except Exception as e:
            self.send_json({"error": str(e)}, 500)

    def handle_image_gen(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length))
            prompt = body.get("prompt", "")
            model_id = body.get("model", "black-forest-labs/FLUX.1-schnell")

            if not prompt:
                self.send_json({"error": "No prompt provided"}, 400)
                return
            if not HF_TOKEN:
                self.send_json({"error": "No HF_TOKEN configured."}, 500)
                return

            # Use new inference providers router for image generation
            url = f"https://router.huggingface.co/hf-inference/models/{model_id}"
            payload = json.dumps({
                "inputs": prompt,
                "parameters": {
                    "num_inference_steps": 4,
                    "width": 768,
                    "height": 768
                }
            }).encode("utf-8")

            req = Request(url, data=payload, headers={
                "Authorization": f"Bearer {HF_TOKEN}",
                "Content-Type": "application/json",
                "Accept": "image/png"
            })

            try:
                with urlopen(req, timeout=120) as resp:
                    content_type = resp.headers.get("Content-Type", "")
                    img_bytes = resp.read()

                    # Response might be JSON with base64 or raw image bytes
                    if "application/json" in content_type:
                        data = json.loads(img_bytes)
                        if isinstance(data, list) and data:
                            img_b64 = data[0].get("image", data[0].get("generated_image", ""))
                        else:
                            img_b64 = data.get("image", data.get("generated_image", ""))
                    else:
                        img_b64 = base64.b64encode(img_bytes).decode("utf-8")

                    if not img_b64:
                        self.send_json({"error": "No image returned from API."}, 500)
                        return

                    self.send_json({"image": img_b64})

            except HTTPError as e:
                code = e.code
                err_body = e.read().decode("utf-8", errors="ignore")
                if code == 503:
                    self.send_json({"error": "Image model is loading, please try again in 20 seconds."}, 503)
                elif code == 401:
                    self.send_json({"error": "Invalid token."}, 401)
                elif code == 410:
                    self.send_json({"error": "This image model is no longer available on the free tier."}, 410)
                else:
                    self.send_json({"error": f"Image API error {code}: {err_body[:200]}"}, code)

            except URLError as e:
                self.send_json({"error": f"Connection error: {str(e.reason)}"}, 500)

        except Exception as e:
            self.send_json({"error": str(e)}, 500)

    def send_json(self, data, status=200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", len(body))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    server = HTTPServer(("0.0.0.0", port), Handler)
    print(f"Gnomon running on port {port}")
    server.serve_forever()
