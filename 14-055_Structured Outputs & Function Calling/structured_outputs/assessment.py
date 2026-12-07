"""Model answer for 14-069: Structured Outputs & Function Calling."""
import json

from pydantic import ValidationError
from schemas import Ticket
from tools_example import REGISTRY, TOOLS
import mock_api


def validate_ticket(raw):
    """Validate a JSON ticket and return a consistent result dictionary."""
    try:
        ticket = Ticket.model_validate_json(raw)
        return {'ok': True, 'result': ticket.model_dump()}
    except ValidationError as error:
        return {'ok': False, 'error': str(error)}


def execute_tool(call):
    """Validate arguments before executing an approved local function."""
    name = call['function']['name']
    if name not in REGISTRY:
        return {'ok': False, 'error': 'Unknown tool'}

    schema, function = REGISTRY[name]
    try:
        # Convert the JSON arguments into a validated Pydantic model.
        arguments = schema.model_validate_json(call['function']['arguments'])
        result = function(**arguments.model_dump())
        return {'ok': True, 'result': result}
    except (ValidationError, LookupError, TypeError, ValueError) as error:
        return {'ok': False, 'error': str(error)}


def run_assistant(prompt, max_rounds=3):
    """Process model replies and tool results within a bounded loop."""
    messages = [{'role': 'user', 'content': prompt}]
    for _ in range(max_rounds):
        reply = mock_api.respond(messages, TOOLS, 'auto')
        messages.append(reply)
        if not reply.get('tool_calls'):
            return reply['content'], messages

        # Preserve each invocation ID so results can be matched to calls.
        for call in reply['tool_calls']:
            result = execute_tool(call)
            messages.append({
                'role': 'tool',
                'tool_call_id': call['id'],
                'content': json.dumps(result),
            })

    return 'Tool round limit reached.', messages


if __name__ == '__main__':
    print('Structured output validation:')
    for mode in ('text', 'json', 'strict'):
        print(mode, validate_ticket(mock_api.structured_response(mode)))

    print('\nAssistant demonstrations:')
    for prompt in ('Hello', 'Check ticket 101', 'both', 'repair', 'missing'):
        answer, history = run_assistant(prompt)
        print(f'\nPrompt: {prompt}\nAnswer: {answer}')
        if prompt == 'repair':
            for message in history:
                if message['role'] == 'tool':
                    print('Tool result:', message['tool_call_id'], message['content'])

    answer, _ = run_assistant('repair', max_rounds=1)
    print('\nRound limit:', answer)
