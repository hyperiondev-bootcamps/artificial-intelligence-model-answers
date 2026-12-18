"""Small, deterministic retrieval laboratory; no model downloads.

Provides lexical (BM25) and dense concept-count search, reciprocal rank
fusion, a heuristic re-ranker, and deterministic query transformations.
"""
import re
from collections import Counter
from math import log, sqrt


# Seven fictional support passages used by the teaching demos.
DOCUMENTS = {
    'A': (
        'WiFi network: restart the router if all devices lose '
        'wireless connectivity.'
    ),
    'B': (
        'VPN error E401: renew your expired VPN certificate '
        'before reconnecting.'
    ),
    'C': (
        'VPN setup: install the remote access client and connect '
        'to the gateway.'
    ),
    'D': (
        'Password reset: verify your identity before resetting '
        'your account password.'
    ),
    'E': (
        'WiFi network: check the laptop adapter if only one device '
        'loses connectivity.'
    ),
    'F': 'Printer error E402: clear the paper jam and restart the printer.',
    'G': (
        'VPN error E403: contact support to check your remote '
        'access permissions.'
    ),
}

# Token groups that stand in for embedding dimensions.
GROUPS = [
    set('wifi wireless network connectivity internet router adapter'.split()),
    set('vpn remote gateway certificate client'.split()),
    set('password account identity credentials reset'.split()),
    set('printer printing paper jam'.split()),
]


def tokens(text):
    """Return lowercase alphanumeric tokens from ``text``."""
    return re.findall(r'[a-z0-9]+', text.lower())


def embed(text):
    """Count how many tokens fall into each concept group."""
    return [sum(term in group for term in tokens(text)) for group in GROUPS]


def cosine(left, right):
    """Return the cosine similarity of two equal-length vectors."""
    norm = sqrt(sum(x * x for x in left) * sum(y * y for y in right))
    if not norm:
        return 0.0
    return sum(x * y for x, y in zip(left, right)) / norm


def dense_search(question, documents=DOCUMENTS, k=4):
    """Return up to ``k`` document keys by concept-vector similarity."""
    query_vector = embed(question)
    scores = [
        (key, cosine(query_vector, embed(text)))
        for key, text in documents.items()
    ]
    ranked = sorted(scores, key=lambda pair: (-pair[1], pair[0]))
    return [key for key, score in ranked if score > 0][:k]


def bm25_search(question, documents=DOCUMENTS, k=4):
    """Return up to ``k`` document keys ranked by BM25."""
    if not documents:
        return []
    counts = {
        key: Counter(tokens(text)) for key, text in documents.items()
    }
    lengths = {key: sum(count.values()) for key, count in counts.items()}
    average_length = sum(lengths.values()) / len(counts) or 1
    scores = {}
    query_terms = set(tokens(question))
    for key, count in counts.items():
        score = 0.0
        for term in query_terms:
            document_frequency = sum(
                term in document_counts
                for document_counts in counts.values()
            )
            idf = log(
                1 + (len(counts) - document_frequency + 0.5)
                / (document_frequency + 0.5)
            )
            term_frequency = count[term]
            length_norm = 0.25 + 0.75 * lengths[key] / average_length
            denominator = term_frequency + 1.5 * length_norm
            score += idf * term_frequency * 2.5 / denominator
        scores[key] = score
    ranked = sorted(scores, key=lambda key: (-scores[key], key))
    return [key for key in ranked if scores[key] > 0][:k]


def fuse(rankings, constant=60):
    """Fuse ranked lists with reciprocal rank fusion.

    ``constant`` is the rank offset (commonly 60). Earlier ranks contribute
    more, and ties break by document key.
    """
    scores = {}
    for ranking in rankings:
        for rank, key in enumerate(dict.fromkeys(ranking), 1):
            scores[key] = scores.get(key, 0) + 1 / (constant + rank)
    return sorted(scores, key=lambda key: (-scores[key], key))


def rerank(question, candidates, documents=DOCUMENTS):
    """Re-rank candidates with a teaching pair scorer.

    This is a heuristic stand-in for a trained cross-encoder. Overlap on
    error codes such as ``e401`` is weighted more heavily than other tokens.
    """
    query_tokens = set(tokens(question))
    codes = {term for term in query_tokens if re.fullmatch(r'e\d+', term)}

    def score(key):
        """Score one candidate by token overlap, codes, and similarity."""
        document_tokens = set(tokens(documents[key]))
        overlap = len(query_tokens & document_tokens)
        code_overlap = len(codes & document_tokens)
        similarity = cosine(embed(question), embed(documents[key]))
        return overlap + 4 * code_overlap + similarity

    unique_candidates = dict.fromkeys(candidates)
    return sorted(unique_candidates, key=lambda key: (-score(key), key))


def transform(question):
    """Expand a question with deterministic rewrites.

    Stands in for LLM query transformation: normalizes a few phrases and
    splits conjunctions, keeping the original question first.
    """
    normalized = question.lower()
    rewritten = re.sub(r'\bwi-fi\b', 'wifi', normalized)
    rewritten = re.sub(r'\bvirtual private network\b', 'vpn', rewritten)
    parts = [
        part.strip()
        for part in rewritten.split(' and ')
        if part.strip()
    ]
    return list(dict.fromkeys([question, rewritten, *parts]))


def hypothetical_document(question):
    """Return a short hypothetical passage for HyDE-style retrieval."""
    lowered = question.lower()
    if 'wireless' in lowered or 'wifi' in lowered:
        return 'WiFi network connectivity: inspect router and laptop adapter.'
    return question
