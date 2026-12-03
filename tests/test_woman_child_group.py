import unittest

import numpy as np
import pandas as pd

from titanic_models import woman_child_group_predict


def rows(records, start):
    frame = pd.DataFrame(records, columns=["Name", "Sex", "Ticket"])
    frame["SibSp"] = 0
    frame["Parch"] = 0
    frame["PassengerId"] = range(start, start + len(frame))
    frame.index = range(len(frame))  # Kaggle's test file reuses train's row index
    return frame


class WomanChildGroupTests(unittest.TestCase):
    def setUp(self):
        self.train = rows([
            ("A, Mrs. Mother", "female", "T1"),   # T1: woman-child group survived
            ("A, Mr. Father", "male", "T1"),      # adult men never count toward the group
            ("B, Mrs. Mother", "female", "T2"),   # T2: woman-child group died
            ("B, Master. Son", "male", "T2"),
            ("C, Miss. Aunt", "female", "T3"),    # T3: mixed outcome
            ("C, Mrs. Mother", "female", "T3"),
        ], start=0)
        self.labels = [1, 0, 0, 0, 1, 0]

    def predict(self, records):
        return woman_child_group_predict(self.train, self.labels, rows(records, start=100))

    def test_boy_survives_when_his_group_survived(self):
        self.assertEqual(self.predict([("A, Master. Boy", "male", "T1")]).tolist(), [1])

    def test_woman_dies_when_her_group_died(self):
        self.assertEqual(self.predict([("B, Miss. Daughter", "female", "T2")]).tolist(), [0])

    def test_mixed_or_unknown_groups_keep_the_sex_rule(self):
        actual = self.predict([
            ("C, Master. Boy", "male", "T3"),
            ("C, Miss. Girl", "female", "T3"),
            ("D, Master. Alone", "male", "T9"),
            ("D, Mrs. Alone", "female", "T9"),
        ])
        self.assertEqual(actual.tolist(), [0, 1, 0, 1])

    def test_adult_men_always_die_and_only_group_labels_matter(self):
        # The father on T1 died, yet T1's woman-child group still counts as survived.
        actual = self.predict([("A, Mr. Uncle", "male", "T1"), ("A, Master. Boy", "male", "T1")])
        self.assertEqual(actual.tolist(), [0, 1])

    def test_rejects_query_rows_that_are_training_rows(self):
        with self.assertRaises(ValueError):
            woman_child_group_predict(self.train, self.labels, self.train)


if __name__ == "__main__":
    unittest.main()
