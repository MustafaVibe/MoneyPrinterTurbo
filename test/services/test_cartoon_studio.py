"""Offline tests for the cartoon studio storyboards (no model, no network)."""

import re
import sys
import tomllib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

STUDIO = Path(__file__).resolve().parents[2] / "scripts" / "cartoon_studio"
sys.path.insert(0, str(STUDIO))

from storyboard import load_storyboard  # noqa: E402

MINIMAL = """
slug = "demo"
hook = "He pressed it… But…"
size = [832, 912]
style = "ink drawing."

[cast]
hero = "a small man"

[[keyframes]]
id = "a"
prompt = "{hero} at a desk."

[[keyframes]]
id = "b"
refs = ["a"]
prompt = "The same man, older."

[[shots]]
id = "one"
keyframe = "a"
seconds = 1.5

[[shots]]
id = "two"
keyframe = "b"
seconds = 2.0

[[sounds]]
file = "synth/press"
shot = "two"
at = -0.25
"""


class StoryboardTests(unittest.TestCase):
    def load(self, text: str):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "story.toml"
            path.write_text(text, encoding="utf-8")
            return load_storyboard(path)

    def test_sounds_follow_their_shot(self):
        board = self.load(MINIMAL)
        self.assertAlmostEqual(board.sounds[0].at, 1.25)
        self.assertAlmostEqual(board.duration, 3.5)
        self.assertEqual(
            board.image_prompt(board.keyframes[0]),
            "a small man at a desk. ink drawing.",
        )

    def test_generated_media_stays_in_the_ignored_storage_folder(self):
        board = self.load(MINIMAL)
        self.assertIn("storage/cartoon_studio/demo", board.clip_path("one").as_posix())

    def test_broken_references_are_rejected(self):
        cases = {
            "refs must come earlier": ('refs = ["a"]', 'refs = ["later"]'),
            "unknown keyframe": ('keyframe = "b"', 'keyframe = "c"'),
            "unknown clip": ('keyframe = "b"', 'keyframe = "b"\nclip = "nine"'),
            "unknown shot": ('shot = "two"', 'shot = "three"'),
            "duplicate shot": ('id = "two"', 'id = "one"'),
            "unknown overlay": ("seconds = 2.0", 'seconds = 2.0\noverlay = "snow"'),
            "must be positive": ("seconds = 2.0", "seconds = 0"),
        }
        for message, (old, new) in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                self.load(MINIMAL.replace(old, new, 1))


class BundledStoryTests(unittest.TestCase):
    def test_every_story_loads_and_is_long_enough_for_creator_rewards(self):
        stories = sorted((STUDIO / "stories").glob("*.toml"))
        self.assertTrue(stories)
        for path in stories:
            with self.subTest(path.name):
                board = load_storyboard(path)
                self.assertGreater(board.duration, 60.5)
                self.assertLess(board.duration, 90)
                cast = tomllib.loads(path.read_text(encoding="utf-8"))["cast"]
                for keyframe in board.keyframes:
                    self.assertLessEqual(
                        set(re.findall(r"\{(\w+)\}", keyframe.prompt)), set(cast)
                    )
                for sound in board.sounds:
                    self.assertRegex(sound.file, r"^(fsd/\d+|synth/\w+(\?.+)?)$")
                    self.assertGreaterEqual(sound.at, 0)
                    self.assertLess(sound.at, board.duration)


if __name__ == "__main__":
    unittest.main()
