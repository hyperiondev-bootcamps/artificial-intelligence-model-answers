"""Conservative teaching cache with explicit intent and version boundaries.

Only two unambiguous intents may be reused. A hit also requires a matching
scope, document version, an unexpired entry, and a cosine score at or above
the threshold.
"""
from retrieval import cosine, embed, tokens


def intent(question):
    """Return a known intent label, or ``None`` if reuse is unsafe.

    Paraphrases of password reset and WiFi router restart are eligible.
    Negations and every other wording are not.
    """
    normal = ' '.join(tokens(question))
    known = {
        'how do i reset my password': 'reset',
        'how can i reset my password': 'reset',
        'how do i restart the wifi router': 'router',
        'how can i restart the wifi router': 'router',
    }
    return known.get(normal)


class SemanticCache:
    """In-memory cache keyed by intent, scope, and document version."""

    def __init__(self):
        """Start with an empty entry list."""
        self.entries = []

    def lookup(self, question, scope, version, now, threshold=0.95):
        """Return a cached answer when every reuse guard passes.

        ``now`` uses the same time units as the TTL passed to ``store``.
        """
        if not 0 < threshold <= 1:
            raise ValueError('Invalid threshold')
        label = intent(question)
        if label is None:
            return None
        matches = []
        for entry in self.entries:
            same_boundary = (
                entry['scope'],
                entry['version'],
                entry['intent'],
            ) == (scope, version, label)
            if not same_boundary or now >= entry['expires']:
                continue
            score = cosine(embed(question), entry['vector'])
            if score >= threshold:
                matches.append((score, entry['answer']))
        if not matches:
            return None
        return max(matches, key=lambda pair: pair[0])[1]

    def store(self, question, answer, scope, version, now, ttl=60):
        """Store an answer when the question has a known intent.

        Empty answers and unknown intents are ignored.
        """
        if ttl <= 0:
            raise ValueError('TTL must be positive')
        label = intent(question)
        if label is None or not answer:
            return
        self.entries.append({
            'scope': scope,
            'version': version,
            'intent': label,
            'vector': embed(question),
            'answer': answer,
            'expires': now + ttl,
        })

    def invalidate(self):
        """Drop every cached entry."""
        self.entries.clear()
