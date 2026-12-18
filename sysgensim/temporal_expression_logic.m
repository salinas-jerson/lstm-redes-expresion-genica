function [Xt, info] = temporal_expression_logic(p, L)
% TEMPORAL_EXPRESSION_LOGIC  Variante de temporal_expression_computation (SysGenSIM) con regulación
% cooperativa AND/OR por módulos cis-reguladores (ver logica_cooperativa.m).
%
%   dG_i/dt = V_i * F_i(theta(t - tau)) - lambda_i * G_i + ruido (Langevin químico)
%   F_i = (alpha_i + (kappa_i - alpha_i) * A_i) * R_i
%
% Todo lo demás (retardos por arista, entradas OU en sensores, Euler-Maruyama, ruido de medición)
% es igual al simulador original. La red, K, h, V, lambda, Z son los de p.
%
% Capa de proteína (opcional, si p.prot_delta existe): cada gen tiene una proteína P_i, NO medida,
%   dP_i/dt = delta_i * (G_i - P_i) + ruido      (traducción beta_i = delta_i: P en unidades de ARNm)
% y la regulación usa la PROTEÍNA del regulador (con el retardo por arista) en lugar de su ARNm.
% delta (degradación de proteína) es más lenta que lambda (ARNm): P es un promedio móvil exponencial
% del ARNm con memoria 1/delta, una variable oculta con memoria larga. Solo se devuelve el ARNm.
%
% Ráfagas transcripcionales (opcional, si p.burst_kon y p.burst_koff existen): modelo telegráfico.
% Cada gen tiene un promotor B_i en {0 (OFF), 1 (ON)}, NO medido, que conmuta como proceso de Markov:
%   OFF -> ON con tasa kon_i * F_i(theta)   (los reguladores modulan la FRECUENCIA de las ráfagas)
%   ON -> OFF con tasa koff_i               (duración media de una ráfaga 1/koff_i)
% y solo se transcribe en ON:  síntesis = V_i * s_i * B_i,  s_i = (kon_i + koff_i) / kon_i,
% de modo que con F = 1 la síntesis media es V_i (misma escala que sin ráfagas). Con koff >> kon*F
% la síntesis media es ~ V_i * F_i (lineal en F, como el modelo original). El estado del promotor es una
% variable oculta discreta con memoria ~1/(kon*F + koff): el ARNm observado deja de ser markoviano.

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

n = p.n; m = p.m; T = p.t_points; dts = p.t_dt; nsub = p.t_substeps; burn = p.t_burnin;
dt = dts / nsub; Nsteps = (burn + T - 1) * nsub;

src = L.src; E = numel(src);
idx = sub2ind([n n], src, L.dst);
K0 = full(p.K(idx)); K0 = K0(:);
he = full(p.h(idx)); he = he(:);
tau = p.t_tau(:);                       % retardo de cada arista (resim_densa.m)
dly = round(tau / dt);

if isempty(p.TF), cand = 1:p.ng; else, cand = p.TF(:)'; end
if isfield(p, 't_sensors') && ~isempty(p.t_sensors)
    sensors = p.t_sensors(:)'; nS = numel(sensors);
elseif p.t_input_frac > 0 && p.t_input_amp > 0
    nS = max(1, round(p.t_input_frac * numel(cand)));
    rp = randperm(numel(cand)); sensors = cand(rp(1:nS));
end
ou_a = dt / p.t_input_tau; ou_b = sqrt(2 * ou_a);

rows = Nsteps + 1; srcOff = (src - 1) * rows; sq_dt = sqrt(dt);
samp_rows = (burn + (0:T-1)) * nsub + 1;
es_and = L.mod_and; es_rep = L.mod_signo < 0; rho = L.mod_rho;
Xt = zeros(T, n, m, 'single');
con_prot = isfield(p, 'prot_delta') && ~isempty(p.prot_delta);
if con_prot
    dlt = p.prot_delta(:); Pt = zeros(T, n, m, 'single');
    if max(dlt) * dt > 0.5, fprintf('Aviso: dt grande para la degradación de proteína\n'); end
else
    Pt = [];
end
con_burst = isfield(p, 'burst_kon') && ~isempty(p.burst_kon);
if con_burst
    kon = p.burst_kon(:); koff = p.burst_koff(:); s_on = (kon + koff) ./ kon;
    Bt = zeros(T, n, m, 'uint8'); samp_set = false(Nsteps + 1, 1); samp_set(samp_rows) = true;
    if max(kon * 3 + koff) * dt > 0.3, fprintf('Aviso: dt grande para la conmutación del promotor\n'); end
else
    Bt = [];
end
fprintf('Simulando expresión temporal con lógica AND/OR (%d puntos, %d réplicas)...\n', T, m);
tic
for im = 1:m
    V = p.V .* p.Zc(:, im) .* p.synthesis_bv(:, im);
    lam = p.lambda .* p.degradation_bv(:, im);
    Kh = max((K0 ./ p.Zt(src, im)) .^ he, realmin);
    H = zeros(rows, n);
    H(1, :) = (V ./ lam)' .* exp(0.5 * randn(1, n));
    if con_prot
        Hp = zeros(rows, n); Hp(1, :) = H(1, :);
    else
        Hp = H;     % sin capa de proteína la regulación usa el ARNm (alias, sin copia)
    end
    if nS > 0, u = randn(nS, 1); end
    inmod = ones(n, 1);
    if con_burst
        B = rand(n, 1) < kon ./ (kon + koff);        % estado inicial ~ ocupación estacionaria con F = 1
        ib = 0; if samp_set(1), ib = 1; Bt(1, :, im) = uint8(B'); end
    end
    for s = 0:Nsteps-1
        G = H(s+1, :)';
        if con_prot
            Gh = Hp(max(s - dly, 0) + 1 + srcOff) .^ he;
        else
            Gh = H(max(s - dly, 0) + 1 + srcOff) .^ he;
        end
        th = Gh ./ (Gh + Kh);
        lth = log(max(th, 1e-12)); l1th = log(max(1 - th, 1e-12));
        q_and = exp(L.Mand * lth);
        q_or = 1 - exp(L.Mor * l1th);
        q = (es_and .* q_and + ~es_and .* q_or) .* exp(L.Mgate * l1th);
        A = 1 - exp(L.Gact * log(max(1 - q, 1e-12)));
        R = exp(L.Grep * log(max(1 - rho .* q .* es_rep, 1e-12)));
        F = (L.tiene_act .* (L.alpha + (L.kappa - L.alpha) .* A) + ~L.tiene_act) .* R;
        if nS > 0
            u = u - ou_a * u + ou_b * randn(nS, 1);
            inmod(sensors) = exp(p.t_input_amp * u - 0.5 * p.t_input_amp^2);
        end
        if con_burst
            % conmutación exacta en el subpaso: P(cambio) = 1 - exp(-tasa * dt)
            r_on = kon .* inmod .* max(F, 0.01);
            cambia = rand(n, 1) < 1 - exp(-(B .* koff + ~B .* r_on) * dt);
            B = xor(B, cambia);
            prod_rate = V .* s_on .* B;
        else
            prod_rate = V .* inmod .* max(F, 0.01);
        end
        deg_rate = lam .* G;
        dG = (prod_rate - deg_rate) * dt + p.t_noise * sq_dt * sqrt(prod_rate + deg_rate) .* randn(n, 1);
        H(s+2, :) = max(G + dG, 0)';
        if con_burst && samp_set(s + 2)
            ib = ib + 1; Bt(ib, :, im) = uint8(B');
        end
        if con_prot
            Pr = Hp(s+1, :)';
            dP = dlt .* (G - Pr) * dt + p.t_noise * sq_dt * sqrt(dlt .* (G + Pr)) .* randn(n, 1);
            Hp(s+2, :) = max(Pr + dP, 0)';
        end
    end
    if con_prot
        Pt(:, :, im) = single(Hp(samp_rows, :));
    end
    Y = H(samp_rows, :);
    MN = generate_parameters(p.measurement_noise_distribution, [T n], p.mn_par1, p.mn_par2, []);
    Xt(:, :, im) = single(Y .* MN);
    fprintf('  réplica %d/%d lista (%.0f s)\n', im, m, toc);
end
info.t = (0:T-1)' * dts; info.dt_int = dt;
info.edges = [src L.dst L.sgn tau]; info.sensors = sensors;
info.proteina = Pt;     % [T x n x m] proteína (no medida), vacío si no hay capa de proteína
info.promotor = Bt;     % [T x n x m] estado del promotor 0/1 (no medido), vacío si no hay ráfagas
end
