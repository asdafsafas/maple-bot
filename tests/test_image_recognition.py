import unittest
from image_recognition import load_image, preprocess_image, recognize_image


class TestImageRecognition(unittest.TestCase):

    def test_load_image(self):
        image = load_image('docs/rune_screenshots/dragon.png')
        self.assertIsNotNone(image)

    def test_preprocess_image(self):
        image = load_image('docs/rune_screenshots/dragon.png')
        preprocessed = preprocess_image(image)
        self.assertIsNotNone(preprocessed)

    def test_recognize_image(self):
        recognized, location = recognize_image('docs/rune_screenshots/dragon.png', 'docs/rune_screenshots/ellinia.png')
        self.assertFalse(recognized)

        recognized, location = recognize_image('docs/rune_screenshots/dragon.png', 'docs/rune_screenshots/dragon.png')
        self.assertTrue(recognized)


if __name__ == '__main__':
    unittest.main()
