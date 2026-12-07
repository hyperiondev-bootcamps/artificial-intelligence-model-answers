"""Deterministic local model simulator, not an inference engine."""
import json


def structured_response(mode):
    if mode == 'text':
        return 'The Wi-Fi is not working. Please investigate.'
    if mode == 'json':
        return json.dumps({'summary': 'Wi-Fi unavailable'})
    if mode == 'strict':
        return json.dumps({'issue': {'summary': 'Wi-Fi unavailable',
                                     'category': 'network'},
                           'priority': 'medium', 'contact': None})
    raise ValueError('Unknown mode')


def call(call_id, name, arguments):
    return {'id': call_id, 'type': 'function', 'function': {
        'name': name, 'arguments': json.dumps(arguments)}}


def respond(messages, tools, tool_choice='auto'):
    """Return scripted assistant messages using a chat-style contract."""
    names = {t['function']['name'] for t in tools}
    results = [m for m in messages if m['role'] == 'tool']
    if results:
        last = json.loads(results[-1]['content'])
        if not last['ok'] and 'valid integer' in last['error'] and len(results) == 1 and 'lookup_ticket' in names:
            return {'role': 'assistant', 'content': None, 'tool_calls': [
                call('repair-1', 'lookup_ticket', {'ticket_id': 101})]}
        return {'role': 'assistant', 'content': 'Support results: ' +
                '; '.join(m['content'] for m in results), 'tool_calls': []}
    prompt = next(m['content'] for m in reversed(messages) if m['role'] == 'user')
    if tool_choice == 'none' or (tool_choice == 'auto' and prompt == 'Hello'):
        return {'role': 'assistant', 'content': 'How can I help?', 'tool_calls': []}
    if isinstance(tool_choice, dict):
        selected = [tool_choice['function']['name']]
    elif 'both' in prompt.lower():
        selected = ['lookup_ticket', 'get_advice']
    else:
        selected = ['get_advice' if 'advice' in prompt.lower() else 'lookup_ticket']
    calls = []
    for i, name in enumerate(selected):
        if name not in names:
            raise ValueError('Tool not declared')
        args = ({'ticket_id': '101' if 'repair' in prompt else
                 999 if 'missing' in prompt else 101} if name == 'lookup_ticket'
                else {'category': 'network'})
        calls.append(call(f'call-{i}', name, args))
    return {'role': 'assistant', 'content': None, 'tool_calls': calls}
