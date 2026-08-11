"""
UNet_model.py
===============
Definition of the loudspeaker-conditioned U-Net 1D architecture 

Neural simulation of the acoustic channel for voice-replay identity spoofing scenarios (Bachelor Thesis, UGR).

Single multi-loudspeaker network: a single network simulates 4 devices by an embedding injected in the bottleneck.

Entry:  1D clean waveform  [Batch, 1, T]  (16 kHz, mono)
Output:   1D "replay" waveform [Batch, 1, T]
Condition: Integer ID of the loudspeaker to simulate (see SPEAKER_TO_ID).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# Mapping loudspeaker -> Integer ID (must match the one used in training)
SPEAKER_TO_ID = {
    "BOOM 3":  0,
    "VM-BS35": 1,
    "iPhone":  2,
    "iPad":    3,
}
ID_TO_SPEAKER = {v: k for k, v in SPEAKER_TO_ID.items()}


class ConditionalUNet(nn.Module):
    def __init__(self, base_channels=32, num_loudspeakers=4, embed_dim=16):
        super().__init__()
        C = base_channels

        # ENCODER
        self.enc1 = nn.Conv1d(1,     C,     kernel_size=15, padding=7,  dilation=1)
        self.enc2 = nn.Conv1d(C,     C * 2, kernel_size=15, padding=14, dilation=2)
        self.enc3 = nn.Conv1d(C * 2, C * 4, kernel_size=15, padding=28, dilation=4)
        self.enc4 = nn.Conv1d(C * 4, C * 8, kernel_size=15, padding=56, dilation=8)

        # BOTTLENECK + LOUDSPEAKEREMBEDDING
        self.bottleneck = nn.Conv1d(C * 8, C * 8, kernel_size=3, padding=1)
        self.device_embedding = nn.Embedding(num_loudspeakers, embed_dim)

        # DECODER
        self.dec0 = nn.Conv1d((C * 8) + embed_dim, C * 8, kernel_size=3, padding=1)

        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='linear', align_corners=False),
            nn.Conv1d(C * 8, C * 4, kernel_size=3, padding=1))
        self.dec1 = nn.Conv1d(C * 12, C * 4, kernel_size=15, padding=56, dilation=8)

        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='linear', align_corners=False),
            nn.Conv1d(C * 4, C * 2, kernel_size=3, padding=1))
        self.dec2 = nn.Conv1d(C * 6, C * 2, kernel_size=15, padding=28, dilation=4)

        self.up3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='linear', align_corners=False),
            nn.Conv1d(C * 2, C, kernel_size=3, padding=1))
        self.dec3 = nn.Conv1d(C * 3, C, kernel_size=15, padding=14, dilation=2)

        self.up4 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='linear', align_corners=False),
            nn.Conv1d(C, C, kernel_size=3, padding=1))
        self.dec4 = nn.Conv1d(C * 2, 1, kernel_size=15, padding=7, dilation=1)

        self.act = nn.LeakyReLU(0.2)

    def forward(self, x, altavoz_id):
        # ENCODER (slicing decimation ::2)
        skip1 = self.act(self.enc1(x));        d1 = skip1[:, :, ::2]
        skip2 = self.act(self.enc2(d1));       d2 = skip2[:, :, ::2]
        skip3 = self.act(self.enc3(d2));       d3 = skip3[:, :, ::2]
        skip4 = self.act(self.enc4(d3));       d4 = skip4[:, :, ::2]

        # BOTTLENECK + loudspeaker conditioning
        btnk = self.act(self.bottleneck(d4))
        emb = self.device_embedding(altavoz_id)
        emb_temporal = emb.unsqueeze(2).expand(-1, -1, btnk.size(2))
        btnk_cond = torch.cat([btnk, emb_temporal], dim=1)
        dec_btnk = self.act(self.dec0(btnk_cond))

        # DECODER with skip connections
        up1 = self.up1(dec_btnk)
        if up1.shape[2] != skip4.shape[2]:
            up1 = F.interpolate(up1, size=skip4.shape[2])
        dec1 = self.act(self.dec1(torch.cat([up1, skip4], dim=1)))

        up2 = self.up2(dec1)
        if up2.shape[2] != skip3.shape[2]:
            up2 = F.interpolate(up2, size=skip3.shape[2])
        dec2 = self.act(self.dec2(torch.cat([up2, skip3], dim=1)))

        up3 = self.up3(dec2)
        if up3.shape[2] != skip2.shape[2]:
            up3 = F.interpolate(up3, size=skip2.shape[2])
        dec3 = self.act(self.dec3(torch.cat([up3, skip2], dim=1)))

        up4 = self.up4(dec3)
        if up4.shape[2] != skip1.shape[2]:
            up4 = F.interpolate(up4, size=skip1.shape[2])
        salida = self.dec4(torch.cat([up4, skip1], dim=1))

        # Empirical DC Offset removal (mean subtraction)
        salida = salida - torch.mean(salida, dim=2, keepdim=True)
        return salida
