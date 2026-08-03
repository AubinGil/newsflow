import numpy as np
from src.nlp.cluster_stories import cluster_records

def test_near_duplicate_titles_cluster_after_embedding_confirmation():
    rows = [{"news_id":"a","title":"Storm closes schools across Toronto","abstract":""},
            {"news_id":"b","title":"Storm closes schools across Toronto region","abstract":""},
            {"news_id":"c","title":"Markets rise after earnings","abstract":""}]
    vectors = np.asarray([[1,0],[.99,.01],[0,1]], dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    result = cluster_records(rows, vectors)
    assert result[0]["cluster_id"] == result[1]["cluster_id"]
    assert result[0]["cluster_size"] == 2
    assert result[2]["cluster_size"] == 1
