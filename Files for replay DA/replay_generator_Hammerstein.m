%% replay_generator_Hammerstein.m
% Apply already estimated filters (.mat) toall .wav in the folder
% generating synthetic replay audios at 16 kHz
%
% EXECUTION: adjust the 3 variables in CONFIGURATION and execute.
% -------------------------------------------------------------------------
clear; close all; clc

%% ===================== CONFIGURATION (edit) ============================
mat_model  = './Hammerstein_filters/Hammerstein BOOM 3.mat'; % .mat with each loudspeaker filters
folder_in  = './clean';          % folder with clean .wav (48 kHz or 16 kHz)
folder_out = './replay';         % out folder (16 kHz)
%% ========================================================================

S = load(mat_model);          % load gm_tiempo, Gm, N, fs
Gm = S.Gm; N = S.N; fs = S.fs;
gm_tiempo = S.gm_tiempo;

if ~exist(folder_out,'dir'), mkdir(folder_out); end
wavs = dir(fullfile(folder_in,'*.wav'));
fprintf('Applying %s to %d audios...\n', mat_model, numel(wavs));

for k = 1:numel(wavs)
    [x_clean, fs_in] = audioread(fullfile(folder_in, wavs(k).name));
    x_clean = x_clean(:,1);   % mono

    % Filters were estimated at 48 kHz: clean audios must be at 48 kHz
    % for the filtering, and then downsampled to 16 kHz. If they enter at
    % another fs, resamples.
    if fs_in ~= fs
        x_clean = resample(x_clean, fs, fs_in);
    end

    % --- Hammerstein model: sum of branches x^m filtered by Gm ---
    len_x = length(x_clean);
    len_fft = len_x + size(Gm,1) - 1;
    G_m_full = fft(gm_tiempo, len_fft);
    y_sim = zeros(len_fft, 1);
    for m = 1:size(Gm,2)
        X_pow = fft(x_clean.^m, len_fft);
        y_sim = y_sim + ifft(X_pow .* G_m_full(:,m), 'symmetric');
    end

    % Downsample to 16 kHz (resample has an anti-aliasing filter) + peak
    % norm.
    y_sim = resample(y_sim, 16000, fs);
    y_sim = y_sim / max(abs(y_sim));

    audiowrite(fullfile(folder_out, wavs(k).name), y_sim, 16000);
end

fprintf('Done! Synthetic replays in: %s\n', folder_out);