function w = taylor_window(N, nbar, sll_db)
% TAYLOR_WINDOW  Taylor taper (column vector) with nbar near-in sidelobes at -sll_db.
%   Base MATLAB only (toolbox equivalent: taylorwin(N, nbar, -sll_db)).
if nargin < 2, nbar = 5; end
if nargin < 3, sll_db = 35; end
A  = acosh(10^(sll_db/20)) / pi;
s2 = nbar^2 / (A^2 + (nbar - 0.5)^2);
m  = 1:nbar-1;
F  = zeros(1, nbar-1);
for i = m
    num = prod(1 - i^2 ./ (s2 * (A^2 + ((m - 0.5)).^2)));
    den = prod(1 - i^2 ./ (setdiff(m, i)).^2);
    F(i) = ((-1)^(i+1)) * 0.5 * num / den;
end
n = ((0:N-1).' - (N-1)/2) / N;               % in (-0.5, 0.5)
w = ones(N, 1);
for i = m
    w = w + 2*F(i)*cos(2*pi*i*n);
end
w = w / max(w);
end
