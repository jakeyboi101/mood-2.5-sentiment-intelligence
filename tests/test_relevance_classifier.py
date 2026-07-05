from mood.mood_engine import classify_article_relevance_v1


def classify(title, source="Example", description="", url="https://example.com", ticker="AMZN"):
    row = {
        "title": title,
        "source": source,
        "publisher": source,
        "description": description,
        "content": description,
        "url": url,
    }
    return classify_article_relevance_v1(row, ticker=ticker, company="Amazon")


def test_media_download_noise_is_excluded():
    result = classify(
        "London 1994 1080p AMZN WEB-DL H264-Cinefeel",
        source="Rlsbb.to",
        url="https://rlsbb.to/london-1994-amzn-web-dl/",
    )
    assert result["classifier_include_decision"] == "exclude"
    assert result["classifier_article_category"] == "media_release_or_download_noise"


def test_shopping_listicle_is_excluded():
    result = classify(
        "We Know What Every Disney Adult Will Be Buying From Amazon This Weekend",
        description="Our picks and things to buy from Amazon.",
    )
    assert result["classifier_include_decision"] == "exclude"
    assert result["classifier_article_category"] == "shopping_or_consumer_listicle"


def test_weak_product_update_is_reduced():
    result = classify(
        "Amazon quietly updated 2023's Fire HD 10 tablet with 4GB of RAM",
        source="The Verge",
        description="The device update adds more RAM to Amazon's tablet.",
    )
    assert result["classifier_include_decision"] == "reduced"
    assert result["classifier_article_category"] == "weak_product_update"


def test_strategic_business_update_is_reduced():
    result = classify(
        "Amazon Leo Is Ready to Begin Limited Internet Service Later This Year",
        source="CNET",
        description="Amazon's satellite internet service will compete with Starlink.",
    )
    assert result["classifier_include_decision"] == "reduced"
    assert result["classifier_article_category"] in {"strategic_business_update", "competitor_or_industry_comparison"}


def test_earnings_or_analyst_news_is_full():
    result = classify(
        "Amazon shares rise after AWS revenue beats expectations",
        source="Reuters",
        description="Investors reacted after earnings and cloud revenue beat analyst expectations.",
    )
    assert result["classifier_include_decision"] == "full"
    assert result["classifier_article_category"] in {"earnings_or_analyst_news", "material_investor_news"}


def test_competitor_cloud_article_is_reduced_or_full():
    result = classify(
        "Meta wants in on the cloud. Is Amazon stock still a buy?",
        source="Yahoo Finance",
        description="Meta may compete with AWS in cloud computing, raising questions for Amazon investors.",
    )
    assert result["classifier_include_decision"] in {"reduced", "full"}
    assert result["classifier_article_category"] == "competitor_or_industry_comparison"
