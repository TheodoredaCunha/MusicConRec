import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import EncodecModel

from model.attention_weighted_pooling import AttentionWeightedPooling
from model.projection import ProjectionHead
from model.chordbeat_encoder import ChordBeatEncoder


class MusicConRec(nn.Module):

    def __init__(
        self,
        codebook_size=1024,
        feature_dim=128,
        proj_dim=128,
        queue_size=4096,
        momentum=0.999,
        train_encodec=True,
        use_chord_beat_encoder=True,
    ):
        super().__init__()

        self.momentum = momentum
        self.use_chord_beat_encoder = use_chord_beat_encoder

        # =========================
        # AUDIO ENCODER
        # =========================

        self.encodec = EncodecModel.from_pretrained(
            "facebook/encodec_24khz"
        )

        self._set_encodec_trainability(train_encodec)

        self.code_embedding = nn.Embedding(
            codebook_size,
            feature_dim
        )

        self.audio_pool = AttentionWeightedPooling(
            feature_dim
        )

        self.audio_proj = ProjectionHead(
            feature_dim,
            out_dim=proj_dim
        )


        # =========================
        # CHORD ENCODER
        # =========================

        if not self.use_chord_beat_encoder:
            return

        self.chord_encoder = ChordBeatEncoder(
            input_dim=13,
            d_model=feature_dim
        )


        # =========================
        # MOMENTUM COPIES
        # =========================

        self.encodec_k = copy.deepcopy(self.encodec)
        self.code_embedding_k = copy.deepcopy(self.code_embedding)
        self.audio_pool_k = copy.deepcopy(self.audio_pool)
        self.audio_proj_k = copy.deepcopy(self.audio_proj)
        self.chord_encoder_k = copy.deepcopy(self.chord_encoder)


        for module in [
            self.encodec_k,
            self.code_embedding_k,
            self.audio_pool_k,
            self.audio_proj_k,
            self.chord_encoder_k
        ]:
            for p in module.parameters():
                p.requires_grad = False


        # =========================
        # QUEUE
        # =========================

        self.register_buffer(
            "queue_audio",
            torch.zeros(queue_size, proj_dim)
        )

        self.register_buffer(
            "queue_chord",
            torch.zeros(queue_size, proj_dim)
        )

        self.register_buffer(
            "queue_ptr",
            torch.zeros(1, dtype=torch.long)
        )

        self.register_buffer(
            "queue_initialized",
            torch.tensor(False)
        )


    def _set_encodec_trainability(self, train_encodec):
        for p in self.encodec.parameters():
            p.requires_grad = False

        if not train_encodec:
            return

        for name, param in self.encodec.named_parameters():
            if "decoder" in name.lower() or "final" in name.lower() or "post" in name.lower():
                param.requires_grad = True

    def flatten_lstm(self):

        for module in self.modules():

            if isinstance(module, nn.LSTM):
                module.flatten_parameters()


    def _encode_audio(
        self,
        audio,
        encodec,
        code_embedding,
        audio_pool,
        audio_proj
    ):

        self.flatten_lstm()

        outputs = encodec.encode(audio)

        audio_codes = outputs["audio_codes"].long()
        audio_scales = outputs["audio_scales"]

        # Keep original shape for Encodec.decode()
        codes_for_embedding = audio_codes.squeeze(0).permute(0, 2, 1)

        # Convert discrete codes into embeddings
        codes_for_embedding = code_embedding(codes_for_embedding)

        # Average over codebooks
        codes_for_embedding = codes_for_embedding.mean(dim=2)

        h = audio_pool(codes_for_embedding)

        z = audio_proj(h)

        return z, h, audio_codes, audio_scales



    def forward(self, audio, chord=None):

        encoder_outputs = []
        capture_encoder = torch.is_grad_enabled() and any(
            p.requires_grad for p in self.encodec.encoder.parameters()
        )
        if capture_encoder:
            handle = self.encodec.encoder.register_forward_hook(
                lambda module, inputs, output: encoder_outputs.append(output)
            )
        try:
            z_audio, h_audio, audio_codes, scales = self._encode_audio(
                audio,
                self.encodec,
                self.code_embedding,
                self.audio_pool,
                self.audio_proj
            )
        finally:
            if capture_encoder:
                handle.remove()

        z_audio = F.normalize(z_audio, dim=-1)


        if capture_encoder:
            if len(encoder_outputs) != 1 or len(audio_codes) != 1:
                raise ValueError("Training the Encodec encoder requires single-frame audio")
            quantized = self.encodec.quantizer.decode(audio_codes[0].transpose(0, 1))
            encoded = encoder_outputs[0]
            # Straight-through estimator: use quantized values with encoder gradients.
            decoder_input = quantized + (encoded - encoded.detach())
            x_recon = self.encodec.decoder(decoder_input)
            if scales[0] is not None:
                x_recon = x_recon * scales[0].view(-1, 1, 1)
        else:
            x_recon = self.encodec.decode(audio_codes, scales)["audio_values"]


        result = {
            "x_recon": x_recon,
            "z_audio": z_audio,
            "h_audio": h_audio,
        }

        if self.use_chord_beat_encoder:
            if chord is None:
                raise ValueError("Chord-beat input is required when the chord-beat encoder is enabled")
            z_chord, h_chord = self.chord_encoder(chord)
            result["z_chord"] = F.normalize(z_chord, dim=-1)
            result["h_chord"] = h_chord

        return result



    @torch.no_grad()
    def forward_momentum(self, audio, chord):

        k_audio,_,_,_ = self._encode_audio(
            audio,
            self.encodec_k,
            self.code_embedding_k,
            self.audio_pool_k,
            self.audio_proj_k
        )

        k_audio = F.normalize(
            k_audio,
            dim=-1
        )

        k_chord,_ = self.chord_encoder_k(chord)

        k_chord = F.normalize(
            k_chord,
            dim=-1
        )

        return k_audio,k_chord



    @torch.no_grad()
    def update_momentum_encoders(self):

        pairs = [
            (self.encodec,self.encodec_k),
            (self.code_embedding,self.code_embedding_k),
            (self.audio_pool,self.audio_pool_k),
            (self.audio_proj,self.audio_proj_k),
            (self.chord_encoder,self.chord_encoder_k)
        ]

        for online,target in pairs:

            for p,q in zip(
                online.parameters(),
                target.parameters()
            ):

                q.data.mul_(self.momentum)
                q.data.add_(
                    (1-self.momentum)*p.data
                )



    @torch.no_grad()
    def update_moco_queue(self, k_audio, k_chord):

        batch_size = k_audio.size(0)
        queue_size = self.queue_audio.size(0)
        ptr = int(self.queue_ptr.item())

        if batch_size > queue_size:
            raise ValueError("Batch size exceeds queue size")

        if ptr + batch_size <= queue_size:

            self.queue_audio[ptr:ptr + batch_size] = k_audio.detach()
            self.queue_chord[ptr:ptr + batch_size] = k_chord.detach()

        else:

            remaining = queue_size - ptr

            self.queue_audio[ptr:] = k_audio[:remaining].detach()
            self.queue_chord[ptr:] = k_chord[:remaining].detach()

            self.queue_audio[:batch_size - remaining] = k_audio[remaining:].detach()
            self.queue_chord[:batch_size - remaining] = k_chord[remaining:].detach()

        self.queue_ptr[0] = (ptr + batch_size) % queue_size