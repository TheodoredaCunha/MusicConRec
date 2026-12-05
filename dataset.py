import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
import torchaudio
import os
import json

from transformers import EncodecModel, AutoProcessor

from preprocessing.audio_preprocess import resample
from preprocessing.chord_beat import chord_beat
from preprocessing.augment import random_pitch_shift, transpose_chord_representation

class MusicBenchDataset(Dataset):
    @staticmethod
    def normalize_audio_path(audio_dir, location):
        cleaned = str(location).replace("\\", "/")
        cleaned = cleaned.lstrip("./")

        if cleaned.startswith("dataset/"):
            cleaned = cleaned[len("dataset/"):]

        return os.path.normpath(os.path.join(audio_dir, cleaned))

    def __init__(self, dataset_dir, audio_dir, augment=False, use_chord_beat_encoder=True):
        self.data_dir = audio_dir
        self.dataset_dir = dataset_dir
        self.augment = augment
        self.use_chord_beat_encoder = use_chord_beat_encoder
        # self.audio_processor = AutoProcessor.from_pretrained("facebook/encodec_24khz")

        with open(self.dataset_dir, "r") as f:
            self.items = json.load(f)

    def __len__(self):
        return len(self.items)
    
    def __getitem__(self, idx):
        item = self.items[idx]

        # =========================
        # AUDIO
        # =========================
        audio_path = self.normalize_audio_path(self.data_dir, item["location"])
        waveform, sr = torchaudio.load(audio_path, normalize=True)
        max_val = waveform.abs().max()
        if max_val > 0:
            waveform = waveform / max_val

        waveform = waveform.clamp(-1.0, 1.0)

        # ensure shape (1, T)
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)

        # =========================
        # CHORD-BEAT
        # =========================
        chord_beat_representation = None
        if self.use_chord_beat_encoder:
            chords = item["chords"]
            chord_times = item["chords_time"]
            beats = item["beats"][1]
            beat_times = item["beats"][0]
            chord_beat_representation = chord_beat(chords, beats, chord_times, beat_times)

        if self.augment:
            waveform, pitch_shift_steps = random_pitch_shift(waveform, sr)
            if self.use_chord_beat_encoder:
                chord_beat_representation = transpose_chord_representation(
                    chord_beat_representation,
                    pitch_shift_steps
                )

        return waveform, chord_beat_representation


def collate_fn(batch):
    waveforms, chord_beats = zip(*batch)

    # find max length
    max_len = max(w.shape[-1] for w in waveforms)

    padded_waveforms = []
    for w in waveforms:
        pad_len = max_len - w.shape[-1]
        w = F.pad(w, (0, pad_len))  # pad time dimension
        padded_waveforms.append(w)

    waveforms = torch.stack(padded_waveforms)  # (B, 1, T)

    if chord_beats[0] is not None:
        chord_beats = torch.nn.utils.rnn.pad_sequence(
            chord_beats,
            batch_first=True
        )
    else:
        chord_beats = None

    return waveforms, chord_beats