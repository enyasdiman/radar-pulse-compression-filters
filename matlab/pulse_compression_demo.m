% PULSE_COMPRESSION_DEMO  LFM matched filter with window-weighted sidelobe suppression.
% Base MATLAB only. (Phased Array Toolbox equivalents: phased.LinearFMWaveform,
% phased.MatchedFilter, taylorwin.)  Run: pulse_compression_demo
clear; clc; close all;

fs = 20e6;  B = 10e6;  T = 20e-6;           % BT = 200
M  = round(fs*T);
t  = ((0:M-1) - (M-1)/2).' / fs;
k  = B/T;
s  = exp(1j*pi*k*t.^2);                      % complex baseband up-chirp

wins = {'Unweighted', ones(M,1);
        'Hamming',    hamming(M);
        'Blackman',   blackman(M);
        'Taylor -35', taylor_window(M, 5, 35);
        'Taylor -45', taylor_window(M, 5, 45)};

figure('Color','w'); hold on; grid on;
fprintf('%-12s %9s %10s\n', 'Window', 'PSLR[dB]', 'SNRloss[dB]');
for i = 1:size(wins,1)
    w = wins{i,2};
    h = w .* conj(flipud(s));                % mismatched matched-filter taps
    y = conv(s, h);                          % noise-free point-target response
    yn = abs(y)/max(abs(y));
    % PSLR: largest sidelobe outside the first null on each side
    [~, pk] = max(yn);
    d = diff(yn);
    r = pk; while r < numel(yn)-1 && d(r) < 0, r = r + 1; end
    l = pk; while l > 2 && d(l-1) > 0, l = l - 1; end
    side = max([yn(1:l); yn(r:end)]);
    loss = 10*log10((sum(abs(s).^2)*sum(abs(h).^2)) / abs(sum(s .* flipud(h)))^2);
    fprintf('%-12s %9.2f %10.2f\n', wins{i,1}, 20*log10(side), loss);
    plot(((0:numel(y)-1) - (M-1))/fs*1e6, 20*log10(yn + eps), 'DisplayName', wins{i,1});
end
xlim([-20 20]); ylim([-90 3]);
xlabel('delay [\mus]'); ylabel('dB'); legend show;
title('LFM pulse compression: sidelobe suppression');
