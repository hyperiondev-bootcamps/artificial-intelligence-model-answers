import json
from mock_api import respond
from tools_example import TOOLS, dispatch


def run(prompt, max_rounds=3, tool_choice='auto'):
    messages = [{'role': 'user', 'content': prompt}]
    for _ in range(max_rounds):
        reply = respond(messages, TOOLS, tool_choice)
        messages.append(reply)
        if not reply['tool_calls']:
            return reply['content'], messages
        for call in reply['tool_calls']:
            result = dispatch(call)
            messages.append({'role': 'tool', 'tool_call_id': call['id'],
                             'content': json.dumps(result)})
        tool_choice = 'auto'
    return 'Tool round limit reached.', messages


if __name__ == '__main__':
    for prompt in ['Hello', 'Check ticket 101', 'both', 'repair', 'missing']:
        answer, history = run(prompt)
        print(prompt, answer)
