import numpy as np

from timelens.store import VectorMatrix


def test_vector_matrix_grows_updates_and_masks_deletes():
    m = VectorMatrix(4)
    for i in range(300):  # forces a capacity doubling past 256
        v = np.zeros(4, np.float32)
        v[i % 4] = 1
        m.upsert(i, video_id=i % 2, vec=v)
    ids, sc = m.scores(np.array([1, 0, 0, 0], np.float32))
    assert len(ids) == 300 and sc[ids == 0][0] == 1.0
    m.remove_video(0)
    ids, _ = m.scores(np.ones(4, np.float32))
    assert len(ids) == 150 and all(i % 2 == 1 for i in ids)
    m.upsert(1, 1, np.array([0, 0, 0, 2], np.float32))
    assert m.get(1)[3] == 2
