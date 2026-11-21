"""
tests/test_voices.py
Automated Voice Inventory and Synthesis Test Suite for JARVIS Multi-Persona Platform.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import voice_manager
import persona_manager


class TestVoiceManager(unittest.TestCase):
    def test_piper_binary_available(self):
        """Verify piper binary is installed locally."""
        piper = voice_manager.find_piper_binary()
        self.assertIsNotNone(piper)
        self.assertTrue(os.path.exists(piper))

    def test_all_persona_voices_installed(self):
        """Verify all 4 persona voice models exist on local disk."""
        personas = ["jarvis", "friday", "karen", "edith"]
        for pid in personas:
            p = persona_manager.get_persona(pid)
            self.assertIsNotNone(p, f"Persona '{pid}' must exist.")
            voice_id = p.voice_id
            onnx, cfg = voice_manager.resolve_voice_paths(voice_id)
            self.assertIsNotNone(onnx, f"Voice '{voice_id}' for persona '{pid}' must exist locally.")
            self.assertTrue(os.path.exists(onnx), f"Model file '{onnx}' must exist.")

    def test_offline_synthesis_to_wav(self):
        """Verify speech synthesis creates a valid WAV file offline."""
        test_wav = "/tmp/test_persona_synth.wav"
        if os.path.exists(test_wav):
            os.remove(test_wav)

        success = voice_manager.synthesize_and_play(
            text="Offline speech test successful.",
            persona_id="friday",
            wav_path=test_wav,
            blocking=False
        )
        self.assertTrue(success)
        self.assertTrue(os.path.exists(test_wav))
        self.assertGreater(os.path.getsize(test_wav), 1000)

        # Cleanup
        if os.path.exists(test_wav):
            os.remove(test_wav)


if __name__ == "__main__":
    unittest.main()
