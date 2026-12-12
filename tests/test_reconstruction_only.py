import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import torch
from torch import nn
from transformers import EncodecConfig, EncodecModel

import train
from dataset import MusicBenchDataset, collate_fn
from inference import MusicConRecInference
from model.model import MusicConRec


class FakeBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Conv1d(1, 1, 1, bias=False)])

    def forward(self, audio):
        return self.layers[0](audio)


class FakeQuantizer(nn.Module):
    def decode(self, codes):
        return torch.zeros_like(codes[0], dtype=torch.float).unsqueeze(1)


class FakeEncodec(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = FakeBranch()
        self.decoder = FakeBranch()
        self.quantizer = FakeQuantizer()

    def encode(self, audio):
        self.encoder(audio)
        codes = torch.zeros(1, audio.size(0), 1, 4, dtype=torch.long, device=audio.device)
        return {"audio_codes": codes, "audio_scales": [None]}

    def decode(self, codes, scales):
        values = self.decoder(self.quantizer.decode(codes[0].transpose(0, 1)))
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
        self.assertIsNotNone(model.encodec.decoder.layers[0].weight.grad)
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
            "batch_size": 2, "num_workers": 0, "epochs": 1, "learning_rate": 1e-6,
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
             patch.object(train, "moco_contrastive_loss", side_effect=AssertionError("unexpected contrastive loss")), \
             patch.object(train, "multi_scale_stft_loss", side_effect=lambda x, y: ((x - y) ** 2).mean()):
            train.train()
            self.assertEqual(dataset.call_count, 2)
            self.assertTrue(all(not call.kwargs["use_chord_beat_encoder"]
                                for call in dataset.call_args_list))
            self.assertTrue(os.path.exists(os.path.join(directory, "best_model_reconstruction_only.pth")))
            self.assertTrue(os.path.exists(os.path.join(directory, "final_model_reconstruction_only.pth")))
            self.assertFalse(os.path.exists(os.path.join(directory, "best_model_stage2.pth")))

    def test_freeze_fraction_counts_parameterized_layers_from_input(self):
        class Branch(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([
                    nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 2),
                    nn.Linear(2, 2), nn.Linear(2, 2),
                ])

        codec = nn.Module()
        codec.encoder = Branch()
        codec.decoder = Branch()
        train.set_encodec_freeze_fractions(codec, 0.5, 0.25)
        self.assertEqual(
            [layer.weight.requires_grad for layer in codec.encoder.layers if isinstance(layer, nn.Linear)],
            [False, False, True, True],
        )
        self.assertEqual(
            [layer.weight.requires_grad for layer in codec.decoder.layers if isinstance(layer, nn.Linear)],
            [False, True, True, True],
        )
        train.set_encodec_freeze_fractions(codec, 0, 1)
        self.assertTrue(all(p.requires_grad for p in codec.encoder.parameters()))
        self.assertTrue(all(not p.requires_grad for p in codec.decoder.parameters()))
        for value in (-0.1, 1.1, float("nan"), True, "0.5"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                train.set_encodec_freeze_fractions(codec, value, 0)

    @patch("model.model.EncodecModel.from_pretrained", side_effect=lambda *args: FakeEncodec())
    def test_stage_one_optimizer_groups_and_scheduler(self, pretrained):
        model = MusicConRec(use_chord_beat_encoder=False)
        train.set_encodec_freeze_fractions(model.encodec, 0, 0)
        hp = {
            "learning_rate": 1e-4, "encoder_learning_rate": 1e-6,
            "decoder_learning_rate": 1e-5,
            "lr_scheduler": {"type": "StepLR", "step_size": 1, "gamma": 0.5},
        }
        optimizer = train.build_stage1_optimizer(model, hp)
        groups = {group["name"]: group for group in optimizer.param_groups}
        self.assertEqual({name: group["lr"] for name, group in groups.items()},
                         {"other": 1e-4, "encoder": 1e-6, "decoder": 1e-5})
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                group = ("encoder" if name.startswith("encodec.encoder.") else
                         "decoder" if name.startswith("encodec.decoder.") else "other")
                self.assertIn(id(parameter), {id(p) for p in groups[group]["params"]})
        all_parameters = [id(p) for group in groups.values() for p in group["params"]]
        self.assertEqual(len(all_parameters), len(set(all_parameters)))

        scheduler = train.build_scheduler(optimizer, hp)
        optimizer.step()
        scheduler.step()
        for name, initial_rate in (("other", 1e-4), ("encoder", 1e-6), ("decoder", 1e-5)):
            self.assertAlmostEqual(groups[name]["lr"], initial_rate * 0.5)

        train.set_encodec_freeze_fractions(model.encodec, 1, 0)
        optimizer = train.build_stage1_optimizer(model, {"learning_rate": 2e-5})
        groups = {group["name"]: group for group in optimizer.param_groups}
        self.assertEqual(set(groups), {"other", "decoder"})
        self.assertEqual(groups["decoder"]["lr"], 2e-5)
        for value in (-1, float("nan"), True, "1e-5"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                train.build_stage1_optimizer(model, {"learning_rate": 1e-4, "encoder_learning_rate": value})

    def test_unfrozen_real_encodec_encoder_receives_reconstruction_gradients(self):
        config = EncodecConfig(hidden_size=8, num_filters=2, num_lstm_layers=1)
        codec = EncodecModel(config)
        with patch("model.model.EncodecModel.from_pretrained", return_value=codec):
            model = MusicConRec(feature_dim=8, use_chord_beat_encoder=False)
        model.eval()
        audio = torch.randn(2, 1, 1280).clamp(-1, 1)
        with torch.no_grad():
            expected = model(audio)["x_recon"]
        train.set_encodec_freeze_fractions(codec, 0, 1)
        actual = model(audio)["x_recon"]
        torch.testing.assert_close(actual, expected)
        ((actual - audio) ** 2).mean().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for p in codec.encoder.parameters()))
        self.assertTrue(all(p.grad is None for p in codec.decoder.parameters()))

    @patch("model.model.EncodecModel.from_pretrained", side_effect=lambda *args: FakeEncodec())
    def test_fully_frozen_reconstruction_only_fails_clearly(self, pretrained):
        hp = {
            "use_chord_beat_encoder": False, "lambda_recon": 0.2,
            "encodec_encoder_freeze_fraction": 1, "encodec_decoder_freeze_fraction": 1,
            "batch_size": 2, "num_workers": 0, "epochs": 1, "learning_rate": 1e-6,
            "traindata_dir": "train.json", "valdata_dir": "val.json",
        }
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(train.json, "load", return_value=hp), \
             patch.object(train, "get_env_paths", return_value=("", "", directory, directory)), \
             patch.object(train, "SummaryWriter", return_value=MagicMock()), \
             patch.object(train, "MusicBenchDataset"), \
             patch.object(train, "DataLoader"):
            with self.assertRaisesRegex(ValueError, "requires an unfrozen"):
                train.train()

    @patch("model.model.EncodecModel.from_pretrained", side_effect=lambda *args: FakeEncodec())
    def test_stage_two_freezes_encodec_after_unfrozen_stage_one(self, pretrained):
        hp = {
            "use_chord_beat_encoder": True, "lambda_recon": 0.2, "lambda_contrastive": 1.0,
            "encodec_encoder_freeze_fraction": 0, "encodec_decoder_freeze_fraction": 0,
            "batch_size": 2, "num_workers": 0, "ntxent_temperature": 0.07,
            "epochs": 1, "learning_rate": 1e-6, "moco_momentum": 0.8, "queue_size": 8,
            "encoder_learning_rate": 2e-7, "decoder_learning_rate": 5e-7,
            "lr_scheduler": {"type": "StepLR", "step_size": 10},
            "traindata_dir": "train.json", "valdata_dir": "val.json",
        }
        trainable_states = []
        models = []

        class TrackingModel(MusicConRec):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                models.append(self)

            def forward(self, audio, chord=None):
                if self.training:
                    trainable_states.append((
                        any(p.requires_grad for p in self.encodec.encoder.parameters()),
                        any(p.requires_grad for p in self.encodec.decoder.parameters()),
                    ))
                return super().forward(audio, chord)

        batch = (torch.ones(2, 1, 4), torch.zeros(2, 2, 13))
        writer = MagicMock()
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(train.json, "load", return_value=hp), \
             patch.object(train, "get_env_paths", return_value=("", "", directory, directory)), \
             patch.object(train, "SummaryWriter", return_value=writer), \
             patch.object(train, "MusicBenchDataset"), \
             patch.object(train, "DataLoader", return_value=[batch]), \
             patch.object(train, "MusicConRec", TrackingModel), \
             patch.object(train, "build_scheduler", wraps=train.build_scheduler) as build_scheduler, \
             patch.object(train, "tqdm", side_effect=lambda items, **kwargs: items), \
             patch.object(train, "multi_scale_stft_loss", side_effect=lambda x, y: ((x - y) ** 2).mean()):
            train.train()
        self.assertEqual(trainable_states, [(True, True), (False, False)])
        self.assertEqual(models[0].momentum, 0.8)
        self.assertEqual(models[0].queue_audio.shape[0], 8)
        self.assertEqual(build_scheduler.call_count, 2)
        self.assertEqual(
            [call.args[0].param_groups[0]["lr"] for call in build_scheduler.call_args_list],
            [1e-6, 1e-6],
        )
        self.assertEqual(
            {group["name"]: group["lr"] for group in build_scheduler.call_args_list[0].args[0].param_groups},
            {"other": 1e-6, "encoder": 2e-7, "decoder": 5e-7},
        )
        for name in ("other", "encoder", "decoder"):
            self.assertTrue(any(call.args[0] == f"Training/Learning_Rate_{name}"
                                for call in writer.add_scalar.call_args_list))
        self.assertEqual(
            [call.args[2] for call in writer.add_scalar.call_args_list
             if call.args[0] == "Loss/Train_Total"],
            [0, 1],
        )

    @patch("model.model.EncodecModel.from_pretrained", side_effect=lambda *args: FakeEncodec())
    def test_stage_two_restores_best_reconstruction_checkpoint(self, pretrained):
        class StageTwoReached(Exception):
            pass

        for epochs, expected_stage1_epochs in ((10, 6), (2, 2)):
            with self.subTest(epochs=epochs), tempfile.TemporaryDirectory() as directory:
                hp = {
                    "use_chord_beat_encoder": True, "lambda_recon": 1.0, "lambda_contrastive": 1.0,
                    "encodec_encoder_freeze_fraction": 0, "encodec_decoder_freeze_fraction": 0,
                    "batch_size": 2, "num_workers": 0, "ntxent_temperature": 0.07,
                    "epochs": epochs, "learning_rate": 1e-6, "queue_size": 32,
                    "traindata_dir": "train.json", "valdata_dir": "val.json",
                }
                stage1_steps = []
                stage2_state = {}
                validation_count = []

                class TrackingModel(MusicConRec):
                    def forward(self, audio, chord=None):
                        if self.training:
                            if not self.encodec.encoder.layers[0].weight.requires_grad:
                                stage2_state.update({key: value.detach().clone()
                                                     for key, value in self.state_dict().items()})
                                raise StageTwoReached()
                            stage1_steps.append(1)
                            with torch.no_grad():
                                self.encodec.encoder.layers[0].weight.fill_(len(stage1_steps))
                        return super().forward(audio, chord)

                def reconstruction_loss(x, y):
                    if torch.is_grad_enabled():
                        return ((x - y) ** 2).mean()
                    validation_count.append(1)
                    return x.new_tensor(float(len(validation_count)))

                def contrastive_loss(z_audio, z_chord, *args, **kwargs):
                    if torch.is_grad_enabled():
                        return z_audio.sum() * 0 + z_chord.sum() * 0
                    return z_audio.new_tensor(20.0 - 2 * len(validation_count))

                batch = (torch.ones(2, 1, 4), torch.zeros(2, 2, 13))
                with patch.object(train.json, "load", return_value=hp), \
                     patch.object(train, "get_env_paths", return_value=("", "", directory, directory)), \
                     patch.object(train, "SummaryWriter", return_value=MagicMock()), \
                     patch.object(train, "MusicBenchDataset"), \
                     patch.object(train, "DataLoader", return_value=[batch]), \
                     patch.object(train, "MusicConRec", TrackingModel), \
                     patch.object(train, "tqdm", side_effect=lambda items, **kwargs: items), \
                     patch.object(train, "multi_scale_stft_loss", side_effect=reconstruction_loss), \
                     patch.object(train, "moco_contrastive_loss", side_effect=contrastive_loss):
                    with self.assertRaises(StageTwoReached):
                        train.train()

                self.assertEqual(len(stage1_steps), expected_stage1_epochs)
                self.assertEqual(len(validation_count), expected_stage1_epochs)
                best = torch.load(os.path.join(directory, "best_model_stage1.pth"), weights_only=True)
                self.assertAlmostEqual(best["encodec.encoder.layers.0.weight"].item(), 1, places=4)
                self.assertEqual(stage2_state.keys(), best.keys())
                for key in best:
                    torch.testing.assert_close(stage2_state[key], best[key])


if __name__ == "__main__":
    unittest.main()
