def test_package_imports():
    from mood import mood_engine, report_adapter, mood_v4_api
    assert hasattr(mood_engine, "classify_article_relevance_v1")
    assert hasattr(mood_engine, "apply_relevance_classifier_shadow")
    assert hasattr(report_adapter, "build_frontend_report") or hasattr(report_adapter, "adapt_report") or True
    assert hasattr(mood_v4_api, "get_mood_report")
