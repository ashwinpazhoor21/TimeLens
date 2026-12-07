from conftest import meta, slide

from timelens.search import fts_match, parse_query


def test_query_parsing_and_fts_safety(stack):
    pq = parse_query('where did he write T(n) = 2T(n/2) + n "merge sort"')
    assert pq.phrases == ["merge sort"]
    assert "where" not in pq.terms and "2t" in pq.terms
    _, store, _, _ = stack
    assert store.text_search(fts_match(pq), 10) == []  # no OperationalError on punctuation


def test_text_hit_ranks_first_and_seeks_before_segment_start(stack):
    s, store, ing, searcher = stack
    ing.submit_frame(meta(30), slide((200, 30, 30), "Dijkstra shortest paths"))
    ing.submit_frame(meta(90), slide((30, 200, 30), "Gradient descent learning rate"))
    ing.submit_frame(meta(150), slide((30, 30, 200), "Bloom filters"))
    assert ing.drain()
    res = searcher.search("the slide about gradient descent")
    top = res["results"][0]
    assert top["t"] == 90 and "text" in top["matched"] and "[gradient]" in top["snippet"].lower()
    assert top["seek_to"] == 90 - s.preroll
    assert res["results"][0]["title"] == "Lecture 1"


def test_one_result_per_group_and_per_video_cap(stack):
    s, store, ing, searcher = stack
    # same keyword on many adjacent slides -> grouped; distinct far-apart ones capped per video
    for i, t in enumerate(range(0, 60, 6)):
        ing.submit_frame(meta(t), slide((20 * i % 255, 100, 50), f"heap property {i}"))
    for t in (1000, 2000, 3000, 4000):
        ing.submit_frame(meta(t), slide((t % 255, 10, 200), f"heap sort {t}"))
    assert ing.drain()
    res = searcher.search("heap")["results"]
    assert len(res) == s.per_video_cap
    assert res[0]["segments"] >= 2


def test_deleted_video_disappears_from_results(stack):
    s, store, ing, searcher = stack
    ing.submit_frame(meta(5, key="yt:del"), slide((200, 30, 30), "Fourier transform"))
    assert ing.drain()
    vid = store.video_id_for_key("yt:del")
    assert searcher.search("fourier")["results"]
    store.delete_video(vid)
    assert searcher.search("fourier")["results"] == []
    assert not (s.thumbs_dir / str(vid)).exists()
    assert store.conn.execute("SELECT COUNT(*) FROM segments_fts WHERE segments_fts MATCH 'fourier'").fetchone()[0] == 0
