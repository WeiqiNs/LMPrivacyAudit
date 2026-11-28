from lmaudit.data import CorpusConfig, build_corpus


def word_tokenizer(text: str) -> dict[str, list[int]]:
    return {"input_ids": [int(w) for w in text.split()]}


def test_split_is_by_document_and_keeps_every_full_chunk():
    # Document d holds tokens d*1000 + i, so every chunk reveals its document; lengths 0..39 tokens.
    docs = [" ".join(str(d * 1000 + i) for i in range(d)) for d in range(40)]
    corpus = build_corpus(docs, word_tokenizer, CorpusConfig(chunk_len=4, seed=3))

    def docs_of(chunks):
        return {int(c[0]) // 1000 for c in chunks}

    member_docs, non_member_docs = docs_of(corpus.members), docs_of(corpus.non_members)
    assert member_docs.isdisjoint(non_member_docs)
    assert set(corpus.member_doc.tolist()) == member_docs
    # Documents shorter than one chunk contribute nothing; the other 36 are all on one side or the other.
    assert member_docs | non_member_docs == set(range(4, 40))
    assert corpus.members.shape[0] + corpus.non_members.shape[0] == sum(d // 4 for d in range(40))
    for chunk in corpus.members:
        assert chunk.tolist() == list(range(int(chunk[0]), int(chunk[0]) + 4))

    # The split is a function of the seed.
    other = build_corpus(docs, word_tokenizer, CorpusConfig(chunk_len=4, seed=4))
    assert docs_of(other.members) != member_docs
