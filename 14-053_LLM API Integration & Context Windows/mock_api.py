"""Local teaching server. No inference, external credentials or network services."""
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
from tokenisation_example import count_tokens, pieces

MODELS = {
    'model-identifier': 128,
    'model-identifier-1': 256,
    'model-identifier-2': 512,
}

class Handler(BaseHTTPRequestHandler):
    def send_json(self, status, data):
        body = json.dumps(data).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        def metadata(model):
            return {'id': model, 'owned_by': 'system', 'object': 'model',
                    'context_window': MODELS[model]}
        if url.path == '/models':
            try:
                limit = max(0, int(parse_qs(url.query).get('limit', ['3'])[0]))
            except ValueError:
                return self.send_json(400, {'error': 'Invalid limit'})
            return self.send_json(200, {'data': [metadata(m) for m in MODELS][:limit]})
        model = url.path.removeprefix('/models/')
        if url.path.startswith('/models/') and model in MODELS:
            return self.send_json(200, metadata(model))
        self.send_json(404, {'error': 'Unknown endpoint or model'})

    def do_POST(self):
        if self.path not in ('/ai/generate', '/v1/chat/completions'):
            return self.send_json(404, {'error': 'Unknown endpoint'})
        # Preserve the earlier unauthenticated endpoint unless auth is supplied.
        auth = self.headers.get('Authorization')
        if (self.path.startswith('/v1/') or auth is not None) and auth != 'Bearer local-demo':
            return self.send_json(401, {'error': 'Invalid demonstration key'})
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 < size <= 100000:
                return self.send_json(400, {'error': 'Invalid body size'})
            data = json.loads(self.rfile.read(size))
            model = data['model']
            messages = data['messages']
            text = '\n'.join(m['content'] for m in messages)
            maximum = data.get('max_tokens', 32)
            if model not in MODELS or type(maximum) is not int or maximum < 1:
                raise ValueError()
            if not text.strip():
                raise ValueError()
        except (ValueError, KeyError, TypeError, AttributeError):
            return self.send_json(400, {'error': 'Invalid payload'})
        n = count_tokens(text)
        if 'max_tokens' in data and n + maximum + 10 > MODELS[model]:
            return self.send_json(400, {'error': 'Context limit exceeded'})
        # Explicit deterministic fault injection, not actual rate limiting.
        if model == 'model-identifier' and data.get('simulate_status') in (429, 500):
            return self.send_json(data['simulate_status'], {'error': 'Simulated temporary failure'})
        time.sleep(0.05)
        answer = {'Explain APIs in one sentence.': 'An API allows software applications to exchange information.',
                  'What is machine learning?': 'Machine learning is a field of AI focused on building systems that learn from data.'}.get(text, 'Mock response: ' + text)
        # Legacy requests without max_tokens retain their predefined response.
        if 'max_tokens' in data:
            answer = b''.join(pieces(answer)[:maximum]).decode('utf-8', errors='ignore')
        if data.get('stream'):
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            fragments = answer.split(' ')
            for i, fragment in enumerate(fragments):
                delta = fragment + (' ' if i < len(fragments)-1 else '')
                event = {'choices': [{'delta': {'content': delta}}]}
                self.wfile.write(('data: ' + json.dumps(event) + '\n\n').encode())
                self.wfile.flush()
                time.sleep(0.03)
            self.wfile.write(b'data: [DONE]\n\n')
            return
        self.send_json(200, {'id': 'chatcmpl-123', 'model': model,
            'choices': [{'message': {'role': 'assistant', 'content': answer}}],
            'usage': {'prompt_tokens': n, 'completion_tokens': count_tokens(answer),
                      'total_tokens': n + count_tokens(answer)}})

if __name__ == '__main__':
    print('Mock API running at http://127.0.0.1:8000', flush=True)
    ThreadingHTTPServer(('127.0.0.1', 8000), Handler).serve_forever()
