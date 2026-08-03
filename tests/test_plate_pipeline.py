import unittest

from plate_pipeline import correct_plate_candidate, is_valid_turkish_plate


class PlatePipelineTests(unittest.TestCase):
    def test_accepts_common_turkish_plate_formats(self):
        self.assertTrue(is_valid_turkish_plate("34ABC123"))
        self.assertTrue(is_valid_turkish_plate("34AB1234"))
        self.assertTrue(is_valid_turkish_plate("07TTT77"))

    def test_repairs_ocr_confusions_in_digit_slots(self):
        self.assertEqual(correct_plate_candidate("O7 TTT 77"), "07TTT77")
        self.assertEqual(correct_plate_candidate("68 ST 97T"), "68ST977")

    def test_combines_noisy_ocr_text(self):
        self.assertEqual(correct_plate_candidate("TR 34 ABC 123"), "34ABC123")
        self.assertEqual(correct_plate_candidate("plaka: 44 KZ0 65"), "44KZO65")

    def test_rejects_invalid_province_code(self):
        self.assertIsNone(correct_plate_candidate("99ABC123"))


if __name__ == "__main__":
    unittest.main()
