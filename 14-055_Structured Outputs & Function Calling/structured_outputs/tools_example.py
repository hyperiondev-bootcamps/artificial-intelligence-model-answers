import json
from pydantic import ValidationError
from schemas import LookupArgs, AdviceArgs


def lookup_ticket(ticket_id: int):
    if ticket_id != 101:
        raise LookupError('Ticket not found')
    return {'ticket_id': ticket_id, 'status': 'open'}


def get_advice(category: str):
    return {'network': 'Check the network connection.',
            'software': 'Restart the application.',
            'hardware': 'Check the power connection.'}[category]


REGISTRY = {'lookup_ticket': (LookupArgs, lookup_ticket),
            'get_advice': (AdviceArgs, get_advice)}
TOOLS = [{'type': 'function', 'function': {
    'name': name, 'description': description,
    'parameters': REGISTRY[name][0].model_json_schema()}}
    for name, description in [
        ('lookup_ticket', 'Retrieve the status of an existing ticket by ID.'),
        ('get_advice', 'Retrieve troubleshooting advice for an issue category.')]]


def dispatch(call):
    try:
        name = call['function']['name']
        if name not in REGISTRY:
            return {'ok': False, 'error': 'Unknown tool'}
        schema, function = REGISTRY[name]
        args = schema.model_validate_json(call['function']['arguments'])
        return {'ok': True, 'result': function(**args.model_dump())}
    except ValidationError as exc:
        return {'ok': False, 'error': str(exc)}
    except (LookupError, TypeError, ValueError) as exc:
        return {'ok': False, 'error': str(exc)}
