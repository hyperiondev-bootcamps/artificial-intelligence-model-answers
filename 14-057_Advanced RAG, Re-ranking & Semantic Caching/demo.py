"""Run the retrieval and semantic-cache teaching demonstrations."""
from cache import SemanticCache
from retrieval import (
    DOCUMENTS,
    bm25_search,
    dense_search,
    fuse,
    hypothetical_document,
    rerank,
    transform,
)


def main():
    """Print search, fusion, re-ranking, and cache examples."""
    question = 'VPN error E401'
    dense = dense_search(question)
    lexical = bm25_search(question)
    fused = fuse([dense, lexical])
    print('Dense:', dense, 'BM25:', lexical, 'Fused:', fused)
    print('Re-ranked:', rerank(question, fused))
    rewritten = transform('virtual private network and password reset')
    print('Queries:', rewritten)
    print('HyDE candidate:', hypothetical_document('wireless internet'))
    cache = SemanticCache()
    cache.store(
        'How do I reset my password?',
        DOCUMENTS['D'],
        'staff',
        'v1',
        0,
    )
    paraphrases = [
        'How can I reset my password?',
        'Do not reset my password',
    ]
    for query in paraphrases:
        print(query, cache.lookup(query, 'staff', 'v1', 1))
    expired = cache.lookup('How can I reset my password?', 'staff', 'v1', 60)
    print('Expired:', expired)


if __name__ == '__main__':
    main()
