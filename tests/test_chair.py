from image_descriptor.evaluation.chair import check_objects, score_answers


def test_every_mistake_is_traced_to_its_cause() -> None:
    check = check_objects(
        "A dog and a cat sit on a couch.",
        detected={"dog", "cat", "book"},
        real={"dog", "book", "chair"},
    )
    assert check.correct == {"dog"}
    assert check.wrong_from_detector == {"cat"}
    assert check.wrong_from_writer == {"couch"}
    assert check.missed_by_detector == {"chair"}
    assert check.missed_by_writer == {"book"}


def test_scores_of_a_style() -> None:
    records = {
        "a.jpg": {"objects": [{"label": "dog"}], "answers": {"simple": "A dog and a cat."}},
        "b.jpg": {"objects": [{"label": "dog"}], "answers": {"simple": "A dog."}},
    }
    scores = score_answers(records, {"a.jpg": {"dog"}, "b.jpg": {"dog", "bus"}})["simple"]
    assert scores["texts"] == 2
    assert scores["chair_objects"] == 0.333
    assert scores["chair_texts"] == 0.5
    assert scores["recall"] == 0.667
    assert scores["wrong_from_writer"] == {"cat": 1}
    assert scores["missed_by_detector"] == {"bus": 1}


def test_text_without_objects() -> None:
    records = {"a.jpg": {"objects": [], "answers": {"simple": "Nothing here."}}}
    assert score_answers(records, {"a.jpg": set()})["simple"]["chair_objects"] == 0
