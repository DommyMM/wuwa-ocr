from __future__ import annotations

import io
import unittest
from contextlib import redirect_stdout

import card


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


if __name__ == "__main__":
    unittest.main()
