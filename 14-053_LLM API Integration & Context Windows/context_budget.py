"""Context and cost calculations for the local AI assistant."""
from tokenisation_example import count_tokens


def fits_context(input_tokens, output_tokens, limit, margin=10):
    """Check whether input, reserved output and margin fit the model."""
    if min(input_tokens, output_tokens, margin) < 0 or limit <= 0:
        raise ValueError('Invalid context budget')
    return input_tokens + output_tokens + margin <= limit


def estimate_cost(input_tokens, output_tokens, input_rate, output_rate):
    """Estimate cost in dollars using rates per million tokens."""
    if min(input_tokens, output_tokens, input_rate, output_rate) < 0:
        raise ValueError('Invalid cost inputs')
    return (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000
