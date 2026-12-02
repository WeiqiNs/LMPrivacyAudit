import pytest

from lmaudit.data import CorpusConfig, _distinct, build_corpus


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


def test_canaries_are_one_full_chunk_from_each_of_their_own_documents():
    docs = [" ".join(str(d * 1000 + i) for i in range(d)) for d in range(40)]
    corpus = build_corpus(docs, word_tokenizer, CorpusConfig(chunk_len=4, canary_docs=10, seed=3))
    canary_docs = [int(c[0]) // 1000 for c in corpus.canaries]
    assert corpus.canaries.shape == (10, 4)
    assert len(set(canary_docs)) == 10 and min(canary_docs) >= 4  # distinct documents, each holding a full chunk
    for chunk in corpus.canaries:
        assert chunk.tolist() == list(range(int(chunk[0]), int(chunk[0]) + 4))
    others = set(corpus.member_doc.tolist()) | set(corpus.non_member_doc.tolist())
    assert others.isdisjoint(canary_docs)
    assert others | set(canary_docs) == set(range(4, 40))
    with pytest.raises(ValueError, match="hold a full chunk"):
        _ = build_corpus(docs, word_tokenizer, CorpusConfig(chunk_len=4, canary_docs=37))


def test_republished_articles_are_kept_once_so_no_copy_can_land_on_the_other_side():
    texts = ["Storm hits coast.", "Markets rise", "storm  hits\ncoast.", "Markets rise", "New story"]
    assert _distinct(texts) == ["Storm hits coast.", "Markets rise", "New story"]
