"""Model answer for Advanced RAG, re-ranking, and semantic caching."""
from cache import SemanticCache
from retrieval import (
    DOCUMENTS,
    bm25_search,
    dense_search,
    fuse,
    rerank,
    transform,
)


def hybrid_search(question, k=3):
    """Combine lexical and dense candidates before re-ranking."""
    if not question.strip() or k < 1:
        raise ValueError('A non-blank question and positive k are required.')
    rankings = [dense_search(question, k=4), bm25_search(question, k=4)]
    return rerank(question, fuse(rankings))[:k]


def expanded_search(question, k=3):
    """Retrieve evidence for each transformed query, then rank the original."""
    if not question.strip() or k < 1:
        raise ValueError('A non-blank question and positive k are required.')
    rankings = []
    for query in transform(question):
        rankings.append(dense_search(query, k=4))
        rankings.append(bm25_search(query, k=4))
    return rerank(question, fuse(rankings))[:k]


def answer_question(question, cache, scope, version, now):
    """Reuse an eligible answer or retrieve the best available passage."""
    if not question.strip():
        raise ValueError('A non-blank question is required.')
    answer = cache.lookup(question, scope, version, now, threshold=0.95)
    if answer is not None:
        return {'answer': answer, 'cache_hit': True}
    results = hybrid_search(question, k=1)
    if results:
        answer = DOCUMENTS[results[0]]
        cache.store(question, answer, scope, version, now, ttl=60)
    else:
        answer = 'No relevant evidence found.'
    return {'answer': answer, 'cache_hit': False}


def main():
    """Print hybrid search results and cache boundary checks."""
    question = 'VPN error E403'
    print('Dense:', dense_search(question))
    print('Hybrid:', hybrid_search(question))
    expanded = expanded_search(
        'virtual private network and password reset',
    )
    print('Expanded:', expanded)
    first = 'How do I reset my password?'
    second = 'How can I reset my password?'
    cache = SemanticCache()
    print('Initial miss:', answer_question(first, cache, 'staff', 'v1', 0))
    print('Paraphrase hit:', answer_question(second, cache, 'staff', 'v1', 1))
    # Seed a fresh cache for each case so only one condition changes.
    cases = [
        ('Changed scope', second, 'guest', 'v1', 1),
        ('Changed version', second, 'staff', 'v2', 1),
        ('Expired', second, 'staff', 'v1', 60),
        ('Negated question', 'Do not reset my password', 'staff', 'v1', 1),
    ]
    for label, query, scope, version, now in cases:
        cache = SemanticCache()
        answer_question(first, cache, 'staff', 'v1', 0)
        result = answer_question(query, cache, scope, version, now)
        print(label + ':', result)


if __name__ == '__main__':
    main()
