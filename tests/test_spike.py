import json

from scripts.spike import correct, save_golden


def test_correct_needs_the_answer_as_its_own_word():
    assert correct("The capital is Paris.", "Paris")
    assert correct("2 + 2 = 4.", "4")
    assert not correct("The comparison is Parisian.", "Paris")
    assert not correct("There are 14 of them.", "4")
    assert not correct("It is about 4.5 or 3,4 units.", "4")


def test_golden_file_is_written_only_with_the_flag(tmp_path):
    path = tmp_path / "golden.json"
    path.write_text("edited by hand")
    save_golden([{"prompt": "p", "answer": "a"}], path, write=False)
    assert path.read_text() == "edited by hand"
    save_golden([{"prompt": "p", "answer": "a"}], path, write=True)
    assert json.loads(path.read_text()) == [{"prompt": "p", "answer": "a"}]
