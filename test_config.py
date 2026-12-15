import tempfile, unittest
from pathlib import Path

import config


class NlpConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()
        config.load()   # يعيد الإعداد العام إلى الأصلي

    def write(self, body):
        p = Path(self.tmp.name) / "c.toml"
        p.write_text(body, encoding="utf-8")
        return p

    def test_nlp_defaults(self):
        c = config.load(self.write("[server]\nport = 8765\n"))
        self.assertEqual((c.nlp_enabled, c.nlp_clickbait_threshold), (1, 0.6))
        self.assertEqual(c.nlp_rules, config.ROOT / "titlenlp.toml")

    def test_nlp_section_read(self):
        c = config.load(self.write('[nlp]\nenabled = 0\nrules = "x.toml"\nclickbait_threshold = 0.4\n'))
        self.assertEqual((c.nlp_enabled, c.nlp_rules, c.nlp_clickbait_threshold),
                         (0, config.ROOT / "x.toml", 0.4))

    def test_nlp_invalid_values(self):
        for body in ("[nlp]\nenabled = 2\n", "[nlp]\nclickbait_threshold = 1.5\n", "[nlp]\nbogus = 1\n"):
            with self.assertRaises(config.ConfigError, msg=body):
                config.load(self.write(body))

    def test_jev_backend_settings(self):
        c = config.load(self.write('[ai]\nclassify_backend = "jev"\njev_url = "http://127.0.0.1:9000"\n'))
        self.assertEqual((c.ai_classify_backend, c.ai_jev_url), ("jev", "http://127.0.0.1:9000"))
        for body in ('[ai]\nclassify_backend = "gpt"\n', '[ai]\njev_url = "http://example.com:8017"\n'):
            with self.assertRaises(config.ConfigError, msg=body):
                config.load(self.write(body))

    def test_project_config_toml_loads(self):
        c = config.load(config.ROOT / "config.toml")
        self.assertEqual(c.nlp_enabled, 1)


if __name__ == "__main__":
    unittest.main()
