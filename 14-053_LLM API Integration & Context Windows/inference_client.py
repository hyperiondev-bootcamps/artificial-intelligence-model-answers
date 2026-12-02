"""Context-aware client for the supplied local mock API."""
import asyncio
import json
import random
import time

import aiohttp
import requests

from api_example import URL, HEADERS, ask, payload
from context_budget import count_tokens, fits_context, estimate_cost


def prepare_request(question, output_tokens=32):
    """Validate the question before sending any HTTP request."""
    question = question.strip()
    if not question or type(output_tokens) is not int or output_tokens <= 0:
        raise ValueError('A question and a positive integer output limit are required')
    input_tokens = count_tokens(question)
    if not fits_context(input_tokens, output_tokens, 128):
        raise ValueError('Request exceeds the context window')
    return {
        'payload': payload(question, maximum=output_tokens),
        'estimated_cost': estimate_cost(input_tokens, output_tokens, 2, 8),
    }


def request_with_retry(data):
    """Retry temporary HTTP failures, then try the alternate model once."""
    for attempt in range(3):
        try:
            return ask(data)
        except requests.HTTPError as error:
            if error.response is None or error.response.status_code not in (429, 500):
                raise
            if attempt < 2:
                time.sleep(0.1 * 2 ** attempt + random.uniform(0, 0.1))
    # Copy the payload so the caller's original model remains unchanged.
    return ask({**data, 'model': 'model-identifier-1'})


def stream_response(data):
    """Yield each text fragment until the server signals completion."""
    with requests.post(URL, json={**data, 'stream': True}, headers=HEADERS,
                       stream=True, timeout=10) as response:
        response.raise_for_status()
        response.encoding = 'utf-8'
        for line in response.iter_lines(chunk_size=1, decode_unicode=True):
            if not line.startswith('data: '):
                continue
            value = line[6:]
            if value == '[DONE]':
                return
            yield json.loads(value)['choices'][0]['delta']['content']
        raise RuntimeError('Stream ended without completion marker')


async def process_batch(questions):
    """Process questions concurrently, preserving their original order."""
    semaphore = asyncio.Semaphore(2)
    timeout = aiohttp.ClientTimeout(total=10)
    async with aiohttp.ClientSession(headers=HEADERS, timeout=timeout) as session:
        async def process_question(question):
            try:
                data = prepare_request(question)['payload']
                async with semaphore:
                    async with session.post(URL, json=data) as response:
                        response.raise_for_status()
                        result = await response.json()
                        return {'question': question,
                                'response': result['choices'][0]['message']['content']}
            except (ValueError, aiohttp.ClientError, asyncio.TimeoutError) as error:
                return {'question': question, 'error': str(error) or 'Request timed out'}
        return await asyncio.gather(*(process_question(q) for q in questions))


if __name__ == '__main__':
    prepared = prepare_request('Define BPE.')
    data = prepared['payload']
    print('Prepared request:', data)
    print(f"Estimated cost: ${prepared['estimated_cost']:.6f}")
    print('Response:', request_with_retry(data))
    print('Fallback:', request_with_retry({**data, 'simulate_status': 429}))
    print('Stream:', end=' ')
    for fragment in stream_response(data):
        print(fragment, end='', flush=True)
    print()
    print('Batch:', asyncio.run(process_batch(['Define BPE.', 'Define SSE.', ''])))
