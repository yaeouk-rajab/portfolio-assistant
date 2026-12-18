from types import SimpleNamespace

from ragshowcase.generate import cited, prefer_specific

SITE = "https://example.com"


def hit(path, host=SITE):
    return (SimpleNamespace(url=host + path if path else None), 0.5)


def urls(hits):
    return [c.url.replace(SITE, "") for c, _ in hits]


def test_list_page_is_dropped_when_the_question_is_about_one_page_under_it():
    hits = [hit("/projects/bookslot"), hit("/projects"), hit("/projects/bookslot"), hit("/resume")]
    assert urls(prefer_specific(hits)) == ["/projects/bookslot", "/projects/bookslot", "/resume"]


def test_list_page_is_kept_when_several_pages_under_it_are_retrieved():
    hits = [hit("/projects/bookslot"), hit("/projects"), hit("/projects/pulsewatch")]
    assert urls(prefer_specific(hits)) == ["/projects/bookslot", "/projects", "/projects/pulsewatch"]


def test_the_blog_and_templates_index_are_dropped_too():
    hits = [hit("/projects/bookslot"), hit("/blog"), hit("/templates"), hit("/projects"), hit("/resume")]
    assert urls(prefer_specific(hits)) == ["/projects/bookslot", "/resume"]


def test_a_list_page_alone_is_kept_so_questions_about_the_blog_still_work():
    hits = [hit("/blog"), hit("/resume"), hit("/")]
    assert prefer_specific(hits) == hits


def test_nothing_changes_without_a_detail_page_and_the_root_is_never_dropped():
    hits = [hit("/projects"), hit("/resume")]
    assert prefer_specific(hits) == hits
    hits = [hit("/"), hit("/projects/x")]
    assert prefer_specific(hits) == hits


def test_other_hosts_and_documents_without_a_url_are_unaffected():
    hits = [hit("/projects"), hit("/projects/x", host="https://other.org"), (SimpleNamespace(url=None), 0.4)]
    assert [c.url for c, _ in prefer_specific(hits)] == [c.url for c, _ in hits]  # a detail page on another host keeps the list


def test_list_pages_are_configurable():
    hits = [hit("/docs/a"), hit("/docs")]
    assert urls(prefer_specific(hits, ("/docs",))) == ["/docs/a"]
    assert prefer_specific(hits, ()) == hits


def test_cited_lists_each_page_once():
    sources = [
        {"n": 1, "title": "a", "url": "https://x/a", "page": None},
        {"n": 2, "title": "a", "url": "https://x/a", "page": None},
        {"n": 3, "title": "b", "url": "https://x/b", "page": None},
    ]
    assert [s["n"] for s in cited("See [1][2] and [3].", sources)] == [1, 3]


def test_a_stray_project_page_low_in_the_results_does_not_hide_the_blog():
    hits = [hit("/"), hit("/"), hit("/projects"), hit("/blog"), hit("/projects/privacy-forge"), hit("/projects/privacy-forge")]
    assert prefer_specific(hits) == hits  # the detail page is not among the first hits


def test_a_question_that_names_the_list_page_keeps_it():
    hits = [hit("/projects/bookslot"), hit("/blog"), hit("/projects"), hit("/resume")]
    assert urls(prefer_specific(hits, question="What has Ahmed written on his blog?")) == ["/projects/bookslot", "/blog", "/resume"]
    assert urls(prefer_specific(hits, question="Which of his projects use Postgres?")) == ["/projects/bookslot", "/projects", "/resume"]
    assert urls(prefer_specific(hits, question="Tell me about bookslot")) == ["/projects/bookslot", "/resume"]
