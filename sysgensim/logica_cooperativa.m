function L = logica_cooperativa(p, cfg)
% LOGICA_COOPERATIVA  Asigna a cada gen una arquitectura cis-reguladora con lógica AND/OR.
%
% Para cada gen destino i con padres activadores Pa y represores Pr (red p.A, A(j,i) = j regula i):
%   - Los activadores se agrupan en módulos (potenciadores) de tamaño 1..3. Un módulo de 2+ entradas
%     es AND (complejo cooperativo: q = prod theta_j) con prob. cfg.p_and, si no OR (q = 1 - prod(1 - theta_j)).
%   - Cada represor, si el gen tiene módulos activadores y con prob. cfg.p_gate, actúa como COMPUERTA
%     de un módulo activador concreto (AND NOT: q_m <- q_m * (1 - theta_r)); si no, se agrupa en módulos
%     represores (AND/OR) que reprimen globalmente: R = prod_m (1 - rho_m * q_m).
%   - Los módulos activadores se combinan por OR (potenciadores independientes): A = 1 - prod(1 - q_m).
%   - Tasa de síntesis relativa: F = (alpha + (kappa - alpha) * A) * R   (F = R si no hay activadores).
% theta_j = Gj^h / (Gj^h + Kj^h) es la ocupación de Hill de cada arista (K y h de SysGenSIM).
%
% Salida L: estructura con matrices dispersas para integrar de forma vectorizada y tablas para guardar.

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

if nargin < 2, cfg = struct(); end
cfg = def(cfg, 'p_and', 0.5);
cfg = def(cfg, 'p_gate', 0.5);
cfg = def(cfg, 'tam_prob', [0.15 0.5 0.35]);   % prob. de módulo de tamaño 1, 2, 3
cfg = def(cfg, 'alpha', [0.05 0.25]);          % expresión basal sin activación (fracción)
cfg = def(cfg, 'kappa', [1.5 3.0]);            % expresión máxima con activación plena
cfg = def(cfg, 'rho', [0.8 0.99]);             % eficacia de cada módulo represor

n = p.n;
[src, dst, sgn] = find(p.A);
sgn = double(sgn(:)); E = numel(src);

mod_e  = zeros(E, 1);      % módulo al que pertenece la arista
rol_e  = zeros(E, 1);      % 1 entrada de módulo activador, 2 entrada de módulo represor, 3 compuerta
mod_gen = []; mod_signo = []; mod_and = []; mod_rho = [];
alpha = ones(n, 1); kappa = ones(n, 1); tiene_act = false(n, 1);
nm = 0;

for i = 1:n
    ea = find(dst == i & sgn > 0); ea = ea(randperm(numel(ea)));
    er = find(dst == i & sgn < 0); er = er(randperm(numel(er)));
    % ---- módulos activadores
    mods_act = [];
    k = 1;
    while k <= numel(ea)
        t = min(numel(ea) - k + 1, tam_aleatorio(cfg.tam_prob));
        nm = nm + 1; mods_act(end + 1) = nm;
        mod_gen(nm) = i; mod_signo(nm) = 1; mod_rho(nm) = 1;
        mod_and(nm) = t > 1 && rand < cfg.p_and;
        mod_e(ea(k:k + t - 1)) = nm; rol_e(ea(k:k + t - 1)) = 1;
        k = k + t;
    end
    if ~isempty(ea)
        tiene_act(i) = true;
        alpha(i) = cfg.alpha(1) + diff(cfg.alpha) * rand;
        kappa(i) = cfg.kappa(1) + diff(cfg.kappa) * rand;
    end
    % ---- represores: compuertas o módulos represores
    libres = [];
    for r = er'
        if ~isempty(mods_act) && rand < cfg.p_gate
            mod_e(r) = mods_act(randi(numel(mods_act))); rol_e(r) = 3;
        else
            libres(end + 1) = r;
        end
    end
    k = 1;
    while k <= numel(libres)
        t = min(numel(libres) - k + 1, tam_aleatorio(cfg.tam_prob));
        nm = nm + 1;
        mod_gen(nm) = i; mod_signo(nm) = -1;
        mod_rho(nm) = cfg.rho(1) + diff(cfg.rho) * rand;
        mod_and(nm) = t > 1 && rand < cfg.p_and;
        mod_e(libres(k:k + t - 1)) = nm; rol_e(libres(k:k + t - 1)) = 2;
        k = k + t;
    end
end

mod_gen = mod_gen(:); mod_signo = mod_signo(:); mod_and = logical(mod_and(:)); mod_rho = mod_rho(:);
ent = rol_e ~= 3;
L.src = src; L.dst = dst; L.sgn = sgn;
L.nm = nm;
L.mod_e = mod_e; L.rol_e = rol_e;
L.mod_gen = mod_gen; L.mod_signo = mod_signo; L.mod_and = mod_and; L.mod_rho = mod_rho;
L.alpha = alpha; L.kappa = kappa; L.tiene_act = tiene_act;
% matrices (módulos x aristas) y (genes x módulos)
L.Mand  = sparse(mod_e(ent &  mod_and(max(mod_e,1))), find(ent &  mod_and(max(mod_e,1))), 1, nm, E);
L.Mor   = sparse(mod_e(ent & ~mod_and(max(mod_e,1))), find(ent & ~mod_and(max(mod_e,1))), 1, nm, E);
L.Mgate = sparse(mod_e(~ent), find(~ent), 1, nm, E);
L.Gact  = sparse(mod_gen(mod_signo > 0), find(mod_signo > 0), 1, n, nm);
L.Grep  = sparse(mod_gen(mod_signo < 0), find(mod_signo < 0), 1, n, nm);
end

function t = tam_aleatorio(pr)
t = find(rand < cumsum(pr), 1);
end

function c = def(c, campo, v)
if ~isfield(c, campo), c.(campo) = v; end
end
