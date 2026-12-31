# databridge-voices

The optional read-aloud voice pack for the Databridge app. Download files are under **Releases**.

## Credits

- **MIST-TTS-Mini-1.0** by Olaverse Ltd (Olaverse Lab), Apache 2.0:
  https://huggingface.co/olaverse/MIST-TTS-Mini-1.0
- Built on **Pocket TTS** by Kyutai, CC-BY-4.0: https://huggingface.co/kyutai/pocket-tts
- Voices used: Yetunde (Yoruba), Zainab (Hausa), Adaeze (Igbo), Blessing (Nigerian Pidgin), each made from a
  recording in **WAXAL** (Google Research and partners), CC-BY-SA-4.0.
- Training recordings include Open.Bible / Biblica (OpenBibleTTS), WAXAL, HiFiTTS-2, Mozilla Common Voice and
  OpenSLR 86. The full list and licences are in `MIST-NOTICE.txt`.

## Changes made

The model was converted to ONNX for Android, two parts were reduced to 8-bit, and the four voices above were
prepared in advance. The full licence is in `MIST-LICENSE.txt`.
