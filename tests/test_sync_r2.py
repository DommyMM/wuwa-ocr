from __future__ import annotations

import unittest

import sync_r2

SCREENSHOT = "a" * 64 + ".jpg"
BACKUPS = [f"db-backups/backup_202612{day}_100000.dump" for day in (28, 29, 30)]


class MirrorTests(unittest.TestCase):
    def test_mirror_holds_the_newest_backups_and_no_imports(self):
        keys = [BACKUPS[2], SCREENSHOT, "imports/site/1.jpg", BACKUPS[0], "reports/2026/12/30/1.json", BACKUPS[1]]
        always = {SCREENSHOT, "reports/2026/12/30/1.json"}
        self.assertEqual(sync_r2.mirrored_keys(keys, 1), always | {BACKUPS[2]})
        self.assertEqual(sync_r2.mirrored_keys(keys, 2), always | set(BACKUPS[1:]))

    def test_only_replaced_and_unfinished_backups_are_stale(self):
        unfinished = BACKUPS[2] + ".ED1e6De6"
        local = [*BACKUPS, unfinished, SCREENSHOT, "db-backups/before-merge.dump"]
        self.assertEqual(sync_r2.stale_backups(local, {BACKUPS[2], SCREENSHOT}), [*BACKUPS[:2], unfinished])


if __name__ == "__main__":
    unittest.main()
