from pydantic import ValidationError
from schemas import Ticket
from mock_api import structured_response

if __name__ == '__main__':
    print(Ticket.model_json_schema())
    for mode in ['text', 'json', 'strict']:
        raw = structured_response(mode)
        try:
            print(mode, Ticket.model_validate_json(raw))
        except ValidationError as exc:
            print(mode, exc)
