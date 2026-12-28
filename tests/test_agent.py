from paperlens.agent import classify_intent, decompose, expand_query


def test_intent_classification():
    assert classify_intent("Compare A and B methods") == "compare"
    assert classify_intent("对比这两篇论文的方法") == "compare"
    assert classify_intent("Summarize this paper") == "summarize"
    assert classify_intent("What evidence supports this claim?") == "find_evidence"
    assert classify_intent("How does the method work?") == "explain"


def test_decompose_compare_fans_out_by_aspect():
    subs = decompose("Compare A and B", "compare")
    assert len(subs) == 4
    assert any("limitations" in s for s in subs)


def test_expand_query_adds_synonyms():
    expanded = expand_query("煤矿分割")
    assert "coal" in expanded and "segmentation" in expanded


def test_agent_answers_with_verified_citations(agent):
    answer = agent.ask("How do point clicks correct 3D segmentation mistakes?")
    assert not answer.abstained
    assert answer.claims
    assert all(claim.chunk_ids for claim in answer.claims)
    assert answer.verification.citation_coverage == 1.0


def test_agent_abstains_off_topic(agent):
    answer = agent.ask("What is the best recipe for sourdough bread?")
    assert answer.abstained
    assert answer.claims == []
    assert answer.retrieval_rounds == 2  # tried expansion before giving up


def test_agent_answers_chinese_query(agent):
    answer = agent.ask("煤矿井下低光照图像增强如何帮助缺陷检测？")
    assert not answer.abstained
    assert any(
        cid.startswith("coal-mine-low-light-imaging")
        for claim in answer.claims for cid in claim.chunk_ids
    )


def test_compare_intent_covers_multiple_documents(agent):
    answer = agent.ask(
        "Compare interactive 3D medical segmentation and PET lesion "
        "segmentation methods and limitations"
    )
    assert answer.intent == "compare"
    docs = {cid.split("::")[0] for cid in answer.retrieved_chunk_ids}
    assert len(docs) >= 2


def test_idf_weighted_evidence_strength_penalizes_absent_terms(sample_chunks):
    from paperlens.agent import evidence_strength
    from paperlens.index import HybridRetriever

    retriever = HybridRetriever(sample_chunks)
    results = retriever.search("segmentation sourdough bread recipe", top_k=4)
    plain = evidence_strength("segmentation sourdough bread recipe", results)
    weighted = evidence_strength(
        "segmentation sourdough bread recipe", results, idf=retriever.idf
    )
    assert weighted < plain
    assert weighted < 0.30  # below the abstention threshold
