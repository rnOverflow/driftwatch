from scripts.spike import correct


def test_correct_needs_the_answer_as_its_own_word():
    assert correct("The capital is Paris.", "Paris")
    assert correct("2 + 2 = 4.", "4")
    assert not correct("The comparison is Parisian.", "Paris")
    assert not correct("There are 14 of them.", "4")
    assert not correct("It is about 4.5 or 3,4 units.", "4")
