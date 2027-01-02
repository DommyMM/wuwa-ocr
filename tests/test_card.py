from __future__ import annotations

import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import cv2
import numpy as np

import card
import data


def echo_panel(cost: int | None = None, shift: tuple[int, int] = (0, 0)) -> np.ndarray:
    """Dark echo crop, with a cost badge drawn `shift` px off its usual place unless cost is None"""
    panel = np.full((413, 369, 3), 20, dtype=np.uint8)
    if cost is not None:
        badge = card.COST_TEMPLATES[cost]
        x, y = 302 + shift[0], 9 + shift[1]
        panel[y:y + badge.shape[0], x:x + badge.shape[1]] = badge[:, :, None]
    return panel


class ResolveEchoMainTests(unittest.TestCase):
    def test_reads_resolve_to_the_level_25_main(self):
        cases = [
            # Icon glyph after a base stat, at a value matching no level 25 main
            (1, "HP ¥", "4.5%", "HP%", "22.8%"),
            (1, "HP ®", "15.5%", "HP%", "22.8%"),
            (1, "ATK XK", "3.6%", "ATK%", "18%"),
            (3, "DEF ®", "7.6%", "DEF%", "38%"),
            # Stats that tie on value, decided by name
            (1, "ATK XK", "18%", "ATK%", "18%"),
            (1, "DEF ®", "18%", "DEF%", "18%"),
            (3, "HP ¥", "30%", "HP%", "30%"),
            (3, "ATK xX", "30%", "ATK%", "30%"),
            # Clean names, and a name illegal for the cost that only its value can place
            (1, "HP", "22.8%", "HP%", "22.8%"),
            (4, "Crit. DMG #", "8.8%", "Crit DMG", "44%"),
            (1, "Crit DMG", "22.8%", "HP%", "22.8%"),
        ]
        for cost, raw_name, raw_value, name, value in cases:
            with self.subTest(cost=cost, raw_name=raw_name, raw_value=raw_value):
                with redirect_stdout(io.StringIO()):
                    resolved = card.resolve_echo_main(cost, raw_name, raw_value)
                self.assertEqual(resolved, {"name": name, "value": value})


class EchoPanelTests(unittest.TestCase):
    def test_cost_badge_is_found_off_its_usual_place(self):
        for cost in (1, 3, 4):
            for shift in ((0, 0), (3, 0), (2, 1), (-4, -4), (4, 4)):
                with self.subTest(cost=cost, shift=shift):
                    self.assertEqual(card.get_echo_cost(echo_panel(cost, shift)), cost)

    def test_only_a_slot_without_a_badge_is_empty(self):
        cases = [(None, [], True), (None, ["Ps pels", "55"], True), (1, [], False)]
        for cost, main_lines, empty in cases:
            with (
                self.subTest(cost=cost, main_lines=main_lines),
                patch.object(card, "_main_strip_lines", return_value=main_lines),
                patch.object(card, "read_substat_rows", return_value=([], [], [])),
                patch.object(card, "match_icon", return_value=("60000015", 0.0, None)),
            ):
                result = card.process_card(echo_panel(cost), "echo5")
                self.assertTrue(result["success"])
                self.assertEqual(result["analysis"] is None, empty)


class SetBadgeTests(unittest.TestCase):
    def test_gray_badge_never_reads_as_a_colored_set(self):
        tidebreaking = data.ELEMENT_TEMPLATES[14]
        for candidates in ([16, 14, 18], [10, 14], [11, 14]):
            with self.subTest(candidates=candidates):
                self.assertEqual(data.determine_element(tidebreaking, candidates), 14)

    def test_colored_badge_never_reads_as_a_gray_set(self):
        self.assertEqual(data.determine_element(data.ELEMENT_TEMPLATES[16], [14, 16]), 16)

    def test_shape_decides_between_the_two_blues(self):
        # Cards draw Wishes of Quiet Snowfall in the blue of Reel of Spliced Memories
        hsv = cv2.cvtColor(data.ELEMENT_TEMPLATES[30], cv2.COLOR_BGR2HSV)
        hsv[:, :, 0][hsv[:, :, 1] > 40] = 109
        badge = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        self.assertEqual(data.determine_element(badge, [24, 30, 31]), 30)


class EchoTemplateTests(unittest.TestCase):
    def test_every_template_is_drawn_on_the_card_background(self):
        # A template saved without alpha has leftover colours baked in, which match as art
        paths = sorted((data.DATA_DIR / "Echoes").glob("*.webp"))
        self.assertEqual({path.stem for path in paths}, set(data.ICON_TEMPLATES))
        for path in paths:
            with self.subTest(echo=path.stem):
                raw = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                self.assertEqual(raw.shape[2], 4)
                clear = raw[:, :, 3] == 0
                self.assertTrue(clear.any())
                drawn = data._read_template_image(path, data.ECHO_BACKGROUND)
                self.assertTrue((drawn[clear] == data.ECHO_BACKGROUND).all())


class ForteTests(unittest.TestCase):
    def test_levels_stay_within_1_and_10_and_unread_is_0(self):
        texts = ["LV.10/10", "LV.10710", "LV.0/10", "LV.7/10", "smudge"]
        with patch.object(card, "tess_batch", return_value=texts):
            result = card.process_card(np.zeros((615, 646, 3), dtype=np.uint8), "forte")

        self.assertEqual(result["analysis"]["levels"], [10, 10, 1, 7, 0])


if __name__ == "__main__":
    unittest.main()
