import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import torch
from torch import nn

import train
from dataset import MusicBenchDataset, collate_fn
from inference import MusicConRecInference
from model.model import MusicConRec


class FakeEncodec(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = nn.Linear(1, 1, bias=False)

    def encode(self, audio):
        codes = torch.zeros(1, audio.size(0), 1, 4, dtype=torch.long, device=audio.device)
        return {"audio_codes": codes, "audio_scales": None}

    def decode(self, codes, scales):
        values = self.decoder.weight.reshape(1, 1, 1).expand(codes.size(1), 1, 4)
        return {"audio_values": values}


class ReconstructionOnlyTests(unittest.TestCase):
    def test_audio_only_dataset_does_not_require_chord_annotations(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "data.json")
            with open(path, "w") as file:
                json.dump([{"location": "sample.wav"}], file)
            dataset = MusicBenchDataset(path, directory, augment=True, use_chord_beat_encoder=False)
            with patch("dataset.torchaudio.load", return_value=(torch.ones(1, 4), 24000)), \
                 patch("dataset.chord_beat", side_effect=AssertionError("unexpected chord preprocessing")):
                audio, chord = dataset[0]
            audio_batch, chord_batch = collate_fn([(audio, chord), (audio, chord)])
            self.assertEqual(audio_batch.shape, (2, 1, 4))
            self.assertIsNone(chord_batch)

    @patch("model.model.EncodecModel.from_pretrained", side_effect=lambda *args: FakeEncodec())
    def test_disabled_encoder_forward_and_checkpoint_inference(self, pretrained):
        model = MusicConRec(use_chord_beat_encoder=False)
        model.eval()
        audio = torch.ones(2, 1, 4)
        output = model(audio)
        self.assertEqual(set(output), {"x_recon", "z_audio", "h_audio"})
        self.assertFalse(any(key.startswith(("chord_encoder", "encodec_k", "queue_"))
                             for key in model.state_dict()))
        loss = output["x_recon"].sum()
        loss.backward()
        self.assertIsNotNone(model.encodec.decoder.weight.grad)
        self.assertIsNone(model.code_embedding.weight.grad)
        self.assertIsNone(next(model.audio_proj.parameters()).grad)

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "model.pth")
            torch.save(model.state_dict(), path)
            inference = MusicConRecInference(path, device="cpu")
            self.assertEqual(inference.get_audio_embedding(audio).shape, (2, 128))
            with self.assertRaisesRegex(ValueError, "without a chord-beat encoder"):
                inference.get_chord_embedding(torch.zeros(1, 1, 13))

    @patch("model.model.EncodecModel.from_pretrained", side_effect=lambda *args: FakeEncodec())
    def test_default_model_still_uses_chord_and_momentum(self, pretrained):
        model = MusicConRec()
        model.eval()
        audio = torch.ones(2, 1, 4)
        chord = torch.zeros(2, 2, 13)
        output = model(audio, chord)
        self.assertEqual(output["z_chord"].shape, (2, 128))
        audio_key, chord_key = model.forward_momentum(audio, chord)
        self.assertEqual(audio_key.shape, chord_key.shape)
        self.assertTrue(any(key.startswith("chord_encoder.") for key in model.state_dict()))
        with self.assertRaisesRegex(ValueError, "Chord-beat input is required"):
            model(audio)

    @patch("model.model.EncodecModel.from_pretrained", side_effect=lambda *args: FakeEncodec())
    def test_training_saves_separate_reconstruction_only_checkpoints(self, pretrained):
        hp = {
            "use_chord_beat_encoder": False, "lambda_recon": 0.2,
            "batch_size": 2, "num_workers": 0,
            "traindata_dir": "train.json", "valdata_dir": "val.json",
        }
        batch = (torch.ones(2, 1, 4), None)
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(train.json, "load", return_value=hp), \
             patch.object(train, "get_env_paths", return_value=("", "", directory, directory)), \
             patch.object(train, "SummaryWriter", return_value=MagicMock()), \
             patch.object(train, "MusicBenchDataset") as dataset, \
             patch.object(train, "DataLoader", return_value=[batch]), \
             patch.object(train, "tqdm", side_effect=lambda items, **kwargs: items), \
             patch.object(train, "range", side_effect=lambda n: range(1), create=True), \
             patch.object(train, "moco_contrastive_loss", side_effect=AssertionError("unexpected contrastive loss")), \
             patch.object(train, "multi_scale_stft_loss", side_effect=lambda x, y: ((x - y) ** 2).mean()):
            train.train()
            self.assertEqual(dataset.call_count, 2)
            self.assertTrue(all(not call.kwargs["use_chord_beat_encoder"]
                                for call in dataset.call_args_list))
            self.assertTrue(os.path.exists(os.path.join(directory, "best_model_reconstruction_only.pth")))
            self.assertTrue(os.path.exists(os.path.join(directory, "final_model_reconstruction_only.pth")))
            self.assertFalse(os.path.exists(os.path.join(directory, "best_model_stage2.pth")))


if __name__ == "__main__":
    unittest.main()
