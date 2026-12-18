function resim_densa(R, mn_sd, t_points, salida, semilla, grado, cfg, h_hill, n_genes, prot_delta, burst, temporal)
% RESIM_DENSA  Red libre de escala MÁS DENSA (generador de SysGenSIM: grado de entrada aleatorio,
% grado de salida en ley de potencia), 100 genes por defecto (n_genes), 0 fenotipos, regulación AND/OR.
%
%   grado   grado medio total (entrada+salida) de SysGenSIM. candA: 5 (~2 reguladores por gen).
%   cfg     lógica (ver logica_cooperativa.m). Por defecto AND predominante y módulos de 2-3 entradas.
%   h_hill  coeficiente de Hill de todas las aristas (candA: 3).
%   n_genes número de genes (por defecto 100 = candA). Si es distinto, los parámetros de nodo se sortean
%           con las mismas distribuciones de candA: V ~ U(0.5,3), lambda ~ U(0.2,1.5), variabilidad
%           biológica N(1,0.1), Zc/Zt = 1 salvo la misma fracción que en candA, sorteada en U(0.5,1).
%   prot_delta [min max] de la degradación de proteína (capa de proteína NO medida; la regulación usa
%           la proteína del regulador). Vacío = sin proteína (como antes). Ej. [0.05 0.3]: vida media
%           2.3-14 u.t. (ARNm: lambda 0.2-1.5 -> 0.5-3.5 u.t.). Se guarda PROT_r<k>.csv aparte.
%   burst   [kon_min kon_max koff_min koff_max]: ráfagas transcripcionales (promotor ON/OFF telegráfico,
%           NO medido; ver temporal_expression_logic.m). kon_i, koff_i ~ U en log entre sus límites.
%           Vacío = sin ráfagas. Ej. [1 4 0.5 2]: ráfagas de 0.5-2 u.t., promotor ON ~43 % del tiempo, ~9 % de ceros
%           ([0.1 1 0.5 3] es demasiado extremo: ON 11 %, 43 % de ceros, genes que nunca se encienden).
%           Se sortean DESPUÉS de la red, la lógica y el ruido de K: con la misma semilla la red es la
%           misma que sin ráfagas. Se guardan burst.csv [gen kon koff] y PROM_r<k>.csv (estado 0/1).
%   temporal   estructura opcional con campos p.t_* que reemplazan los de p_candA.mat (t_dt, t_substeps,
%           t_burnin, t_noise, t_delay_min, t_delay_max, t_input_frac, t_input_amp, t_input_tau). La usa la
%           pestaña «Temporal expression» de sysgensim_gui.m; vacía = valores de p_candA.mat.
%
% Parámetros de nodo (V, lambda, Z, variabilidad biológica, ruido) se toman de p_candA.mat.
% Umbrales K: se calibran con dos simulaciones piloto para que cada K quede cerca de la mediana de
% expresión de su regulador (K = mediana * exp(N(0, 0.5^2))). Si K cae fuera del rango que recorre el
% regulador, la ocupación de Hill es casi constante y la interacción no deja rastro en los datos.
%
% Salida (carpeta 'salida'): IND_r<k>.csv (expresión medida, tiempos x genes), edges.csv, edges_logica.csv,
% modulos.csv, genes_logica.csv, p.mat y, si corresponde, PROT_r<k>.csv/prot_delta.csv o PROM_r<k>.csv/burst.csv.
% Uso (desde la raíz del repositorio; o scripts/00_generar_datos.sh, o la pestaña «Temporal expression» de sysgensim_gui):
%   octave --no-gui --eval "pkg load statistics; addpath('sysgensim'); resim_densa(1, 0.02, 100000, 'datos/densa20_g200_t100k', 1, 20, [], [], 200)"
%   (conjunto A: 200 genes, grado 20, lógica AND/OR)
%   ... resim_densa(1, 0.02, 100000, 'datos/prot20_g200_t100k', 1, 20, [], [], 200, [0.05 0.3])      (B: + proteína no medida)
%   ... resim_densa(1, 0.02, 100000, 'datos/burst20_g200_t100k', 1, 20, [], [], 200, [], [1 4 0.5 2]) (C: + ráfagas)

% Extensión de SysGenSIM desarrollada para la tesis «Modelado de redes de expresión genética
% usando la red recurrente LSTM» (UNSAAC, 2026). Basada en SysGenSIM 1.2, Copyright © 2011 CRS4 Srl,
% http://sysgensim.sourceforge.net/ (ver doc/AUTHORS y README.md de esta carpeta).
%
% This program is free software; you can redistribute it and/or modify it
% under the terms of the GNU General Public License as published by the
% Free Software Foundation; either version 2 of the License, or (at your
% option) any later version.
%
% This program is distributed in the hope that it will be useful, but
% WITHOUT ANY WARRANTY; without even the implied warranty of
% MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General
% Public License for more details.
%
% You should have received a copy of the GNU General Public License along
% with this program (doc/COPYING). If not, see <http://www.gnu.org/licenses/>.
if nargin < 6 || isempty(grado), grado = 10; end
if nargin < 7 || isempty(cfg)
    cfg = struct('p_and', 0.8, 'p_gate', 0.5, 'tam_prob', [0.1 0.45 0.45]);
end
if nargin < 8 || isempty(h_hill), h_hill = 3; end
if nargin < 9 || isempty(n_genes), n_genes = 100; end
if nargin < 10, prot_delta = []; end
if nargin < 11, burst = []; end
if nargin < 12, temporal = struct(); end
raiz = fileparts(mfilename('fullpath'));   % carpeta de sysgensim
addpath(raiz);
rand('state', semilla); randn('state', semilla);
S = load(fullfile(raiz, 'entradas', 'p_candA.mat')); p = S.p;   % parámetros base de SysGenSIM (candA)
for f = fieldnames(temporal)'
    p.(f{1}) = temporal.(f{1});
end
if n_genes ~= p.n
    n = n_genes;
    fc = mean(p.Zc(:, 1) < 1); ft = mean(p.Zt(:, 1) < 1);
    p.n = n; p.ng = n;
    p.V = 0.5 + 2.5 * rand(n, 1);
    p.lambda = 0.2 + 1.3 * rand(n, 1);
    p.synthesis_bv = 1 + 0.1 * randn(n, 1);
    p.degradation_bv = 1 + 0.1 * randn(n, 1);
    p.Zc = ones(n, 1); k = rand(n, 1) < fc; p.Zc(k) = 0.5 + 0.5 * rand(sum(k), 1);
    p.Zt = ones(n, 1); k = rand(n, 1) < ft; p.Zt(k) = 0.5 + 0.5 * rand(sum(k), 1);
end
n = p.n;

% ---- red libre de escala (SysGenSIM) y signos por nodo
A = random_in_power_out_network(n, grado);
A(1:n+1:end) = 0;
A = sign_assignment(double(A ~= 0), 'node-wise', p.positive_sign_probability);
p.A = sparse(A);
p.TF = find(any(p.A, 2)); p.n_TF = numel(p.TF);
[src, dst] = find(p.A); E = numel(src);
p.h = sparse(src, dst, h_hill, n, n);
p.K = sparse(src, dst, 1, n, n);
p.t_tau = p.t_delay_min + (p.t_delay_max - p.t_delay_min) * rand(E, 1);
L = logica_cooperativa(p, cfg);
ruido_K = exp(0.5 * randn(E, 1));
if ~isempty(prot_delta)
    p.prot_delta = prot_delta(1) + diff(prot_delta) * rand(n, 1);
end
if ~isempty(burst)
    p.burst_kon = exp(log(burst(1)) + log(burst(2) / burst(1)) * rand(n, 1));
    p.burst_koff = exp(log(burst(3)) + log(burst(4) / burst(3)) * rand(n, 1));
end
fprintf('Red: %d aristas, reguladores por gen: media %.2f, máx %d\n', E, E / n, max(accumarray(dst, 1, [n 1])));

% ---- calibración de K con pilotos (1 réplica, sin ruido de medición)
pp = p; pp.m = 1; pp.t_points = 1500; pp.mn_par2 = 0;
pp.Zc = p.Zc(:, 1); pp.Zt = p.Zt(:, 1);
pp.synthesis_bv = p.synthesis_bv(:, 1); pp.degradation_bv = p.degradation_bv(:, 1);
for it = 1:2
    [Xp, infop] = temporal_expression_logic(pp, L);
    if isempty(prot_delta)
        med = median(double(Xp(500:end, :, 1)))';
    else   % el regulador actúa como proteína: K se calibra con la mediana de la proteína
        med = median(double(infop.proteina(500:end, :, 1)))';
    end
    pp.K = sparse(src, dst, max(med(src), 1e-3) .* ruido_K .* pp.Zt(src), n, n);
    pp.t_sensors = infop.sensors;
end
p.K = pp.K; p.t_sensors = pp.t_sensors;

% ---- simulación final
p.m = R;
p.Zc = repmat(p.Zc(:, 1), 1, R); p.Zt = repmat(p.Zt(:, 1), 1, R);
p.synthesis_bv = repmat(p.synthesis_bv(:, 1), 1, R);
p.degradation_bv = repmat(p.degradation_bv(:, 1), 1, R);
p.mn_par2 = mn_sd; p.t_points = t_points;
[Xt, info] = temporal_expression_logic(p, L);

if exist(salida, 'dir') ~= 7, mkdir(salida); end
for im = 1:R
    dlmwrite(sprintf('%s/IND_r%d.csv', salida, im), double(Xt(:, :, im)), 'precision', '%.6g');
end
if ~isempty(info.proteina)
    for im = 1:R
        dlmwrite(sprintf('%s/PROT_r%d.csv', salida, im), double(info.proteina(:, :, im)), 'precision', '%.6g');
    end
    dlmwrite([salida '/prot_delta.csv'], p.prot_delta, 'precision', '%.6g');
end
if ~isempty(info.promotor)
    for im = 1:R
        dlmwrite(sprintf('%s/PROM_r%d.csv', salida, im), double(info.promotor(:, :, im)));
    end
    dlmwrite([salida '/burst.csv'], [(1:n)' p.burst_kon p.burst_koff], 'precision', '%.6g');
end
idx = sub2ind([n n], src, dst);
Keff = full(p.K(idx)) ./ p.Zt(src, 1);
dlmwrite([salida '/edges.csv'], [src dst L.sgn Keff full(p.h(idx)) info.edges(:, 4)], 'precision', '%.8g');
dlmwrite([salida '/edges_logica.csv'], [src dst L.sgn L.mod_e L.rol_e]);
dlmwrite([salida '/modulos.csv'], [(1:L.nm)' L.mod_gen L.mod_signo double(L.mod_and) L.mod_rho], 'precision', '%.6g');
dlmwrite([salida '/genes_logica.csv'], [(1:n)' double(L.tiene_act) L.alpha L.kappa], 'precision', '%.6g');
save('-text', [salida '/p.mat'], 'p', 'L');
fprintf('Guardado en %s\n', salida);
end
