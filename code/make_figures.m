% make_figures.m  MATLAB twin of make_fig_ident3d.py.
%
% Reads only ../figdata/fisher_surface.csv, which is the same file the Python
% renderer reads, so the two cannot disagree. Produces the two panels of the
% identifiability figure.
%
% Requires R2020a or later for exportgraphics.
%
% The article carries the Python output; this file draws the same two
% surfaces from the same CSV.

function make_figures()
here = fileparts(mfilename('fullpath'));
D = fullfile(here, '..', 'figdata');
OUT = fullfile(here, 'out');
if ~exist(OUT, 'dir'), mkdir(OUT); end
set(groot, 'defaultAxesFontName', 'Times New Roman', ...
    'defaultTextFontName', 'Times New Roman', ...
    'defaultAxesFontSize', 8, 'defaultTextFontSize', 7, ...
    'defaultAxesTickDir', 'in', 'defaultAxesLineWidth', 0.6);

T = readtable(fullfile(D, 'fisher_surface.csv'));
[X, Y, Zh] = togrid(T, 'crlb_h');
[~, ~, Zk] = togrid(T, 'cond_fim');

panel(X, Y, Zh, '\sigma_h / %', OUT, 'f11a_crlbh', ...
      'bound falls with rate and with Re');
panel(X, Y, Zk, '\kappa(F)', OUT, 'f11b_cond', ...
      'disparity grows with rate');

fprintf('Figures written to %s\n', OUT);
end


function [X, Y, Z] = togrid(T, col)
% The CSV is the long form of a regular grid, so reshaping is enough.
rate = unique(T.C_rate);
re = unique(T.Reynolds);
[X, Y] = ndgrid(rate, re);
Z = reshape(T.(col), numel(rate), numel(re));
end


function panel(X, Y, Z, zlab, OUT, name, note)
f = figure('Units', 'inches', 'Position', [1 1 2.85 2.05], 'Color', 'w');
ax = axes(f); %#ok<LAXES>
surf(ax, X, Y, Z, 'EdgeColor', 'none');
shading(ax, 'interp');
colormap(ax, parula);
lighting(ax, 'gouraud');
camlight(ax, 'headlight');
material(ax, 'dull');
grid(ax, 'on');
ax.GridAlpha = 0.25;
view(ax, 118, 24);   % matches the Python azimuth of -62
pbaspect(ax, [1.35 1 0.65]);
xlabel(ax, 'discharge rate / C');
ylabel(ax, 'Re');
zlabel(ax, zlab);
text(ax, 0.00, 1.02, note, 'Units', 'normalized', 'FontSize', 6.3);
exportgraphics(f, fullfile(OUT, [name '.pdf']), 'ContentType', 'vector', ...
    'BackgroundColor', 'w');
exportgraphics(f, fullfile(OUT, [name '.png']), 'Resolution', 300);
close(f);
end
