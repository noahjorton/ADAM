"""Tests for ADAM's independent Desire module."""

import unittest

from adam.desire import DesireModule


class DesireModuleTests(unittest.TestCase):
    def test_forms_and_releases_desires_independently(self):
        desire = DesireModule()
        wanted = object()

        first = desire.form(wanted)
        self.assertIs(first.object, wanted)
        self.assertEqual(desire.active(), (first,))
        self.assertTrue(desire.release(first.id))
        self.assertEqual(desire.active(), ())
        self.assertFalse(desire.release(first.id))

    def test_multiple_desires_remain_distinct(self):
        desire = DesireModule()
        first = desire.form("first")
        second = desire.form("second")

        self.assertNotEqual(first.id, second.id)
        self.assertEqual(desire.active(), (first, second))


if __name__ == "__main__":
    unittest.main()
