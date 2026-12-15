from conftest import meta, slide

RED, BLUE = (200, 30, 30), (30, 30, 200)


def test_same_slide_extends_one_segment(stack):
    s, store, ing, _ = stack
    for i, t in enumerate([10.0, 13.0, 16.0]):
        ing.submit_frame(meta(t), slide(RED, "Binary search trees", noise=2, seed=i))
    assert ing.drain()
    segs = store.conn.execute("SELECT t_start, t_end, n_samples FROM segments").fetchall()
    assert [tuple(r) for r in segs] == [(10.0, 16.0, 3)]


def test_new_content_starts_new_segment(stack):
    s, store, ing, _ = stack
    ing.submit_frame(meta(10), slide(RED, "Binary search trees"))
    ing.submit_frame(meta(13), slide(BLUE, "Hash tables"))
    assert ing.drain()
    rows = store.conn.execute("SELECT t_start, ocr_text FROM segments ORDER BY t_start").fetchall()
    assert [(r[0], r[1]) for r in rows] == [(10.0, "Binary search trees"), (13.0, "Hash tables")]


def test_heartbeat_extends_open_segment_and_unmatched_asks_for_frame(stack):
    s, store, ing, _ = stack
    ing.submit_frame(meta(10), slide(RED, "A"))
    ing.submit_heartbeat(meta(13))
    ing.submit_heartbeat(meta(16))
    assert ing.drain()
    assert tuple(store.conn.execute("SELECT t_start, t_end, n_samples FROM segments").fetchone()) == (10, 16, 3)
    ing.submit_heartbeat(meta(500))  # far away (e.g. after a seek) -> cannot attribute -> request a real frame
    assert ing.drain()
    assert ing.wants_frame("yt:abc")
    ing.submit_frame(meta(500), slide(BLUE, "B"))
    assert ing.drain()
    assert not ing.wants_frame("yt:abc")


def test_rewatch_attaches_to_existing_segment(stack):
    s, store, ing, _ = stack
    ing.submit_frame(meta(100), slide(RED, "Recurrences"))
    ing.submit_frame(meta(103), slide(RED, "Recurrences"))
    ing.submit_frame(meta(400), slide(BLUE, "Graphs"))  # skip ahead
    ing.submit_frame(meta(101), slide(RED, "Recurrences"))  # seek back into the first slide
    assert ing.drain()
    assert store.conn.execute("SELECT COUNT(*) FROM segments").fetchone()[0] == 2


def test_slide_build_promotes_fuller_representative(stack):
    s, store, ing, _ = stack
    ing.submit_frame(meta(10), slide(RED, "Merge sort\nsplit array halves recurse merge"))
    ing.submit_frame(meta(13), slide(RED, "Merge sort\nsplit array halves recurse merge\nrecurrence"))
    assert ing.drain()
    row = store.conn.execute("SELECT t_start, t_rep, ocr_text FROM segments").fetchone()
    assert row[0] == 10 and row[1] == 13 and row[2].endswith("recurrence")


def test_videos_are_kept_apart(stack):
    s, store, ing, _ = stack
    ing.submit_frame(meta(10, key="yt:aaa"), slide(RED, "same"))
    ing.submit_frame(meta(10, key="yt:bbb", title="Other"), slide(RED, "same"))
    assert ing.drain()
    assert store.conn.execute("SELECT COUNT(DISTINCT video_id) FROM segments").fetchone()[0] == 2
