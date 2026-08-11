%% Synchronized Swept-Sine method for analysis and identification of Nonlinear Systems
%
% The example presented in this code shows the synchronized swept-sine
% method applied to a simple non-linear system. All the steps:  signal
% generation, estimation of Higher Harmonic Frequency Responses, and
% estimation of the filters of the Generalized Hammerstein model (Diagonal
% Volterra Kernels) are shown.

% [Novak et al. (2015)] 
% A. Novak, P. Lotton & L. Simon (2015), "Synchronized Swept-Sine: Theory, 
%      Application, and Implementation", Journal of the Audio Engineering 
%      Society. Vol. 63(10), pp. 786-798.
%
% Antonin Novak (antonin.novak@univ-lemans.fr), 26/10/2018
% Laboratoire d'Acoustique de l'UniversitÃ© du Mans (LAUM, UMR CNRS 6613), 
% 72085 Le Mans, France
%
% https://ant-novak.com
%
%
clear; close all; clc

% -- generation of the swept-sine signal
fs = 48000;          % sampling frequency
f1 = 20;             % start frequency
f2 = 20e3;           % end frequency
T = 10;              % time duration

L = T/log(f2/f1);
t = (0:1/fs:T-1/fs).';
x = sin(2*pi*f1*L*(exp(t/L)));

% Añadido para poder reproducirse en un altavoz
% audiowrite('SS 48 kHz 20 a 20 kHz.wav', x, fs);

%% Nonlinear system
% WINDOWS
% carpeta_respuestas_SS = 'C:\Users\gordi\OneDrive - UNIVERSIDAD DE GRANADA\GRADO EN INGENIERÍA DE TECNOLOGÍAS DE TELECOMUNICACIÓN\4 AÑO\2º CUATRIMESTRE\TFG\DATOS\Respuestas al SS\Sin caja';
% carpeta_VCTK_limpios = 'C:\Users\gordi\OneDrive - UNIVERSIDAD DE GRANADA\GRADO EN INGENIERÍA DE TECNOLOGÍAS DE TELECOMUNICACIÓN\4 AÑO\2º CUATRIMESTRE\TFG\SCRIPTS\VCTK limpio\test';
% carpeta_VCTK_grabados = 'C:\Users\gordi\OneDrive - UNIVERSIDAD DE GRANADA\GRADO EN INGENIERÍA DE TECNOLOGÍAS DE TELECOMUNICACIÓN\4 AÑO\2º CUATRIMESTRE\TFG\SCRIPTS\VCTK grabaciones\Sin caja\iPhone\test';

% MAC
carpeta_respuestas_SS = '/Users/javito/Library/CloudStorage/OneDrive-UNIVERSIDADDEGRANADA/GRADO EN INGENIERÍA DE TECNOLOGÍAS DE TELECOMUNICACIÓN/4 AÑO/2º CUATRIMESTRE/TFG/DATOS/Respuestas al SS/Sin caja';
carpeta_VCTK_limpios = '/Users/javito/Library/CloudStorage/OneDrive-UNIVERSIDADDEGRANADA/GRADO EN INGENIERÍA DE TECNOLOGÍAS DE TELECOMUNICACIÓN/4 AÑO/2º CUATRIMESTRE/TFG/SCRIPTS/VCTK limpio/test';

%carpeta_VCTK_grabados = '/Users/javito/Library/CloudStorage/OneDrive-UNIVERSIDADDEGRANADA/GRADO EN INGENIERÍA DE TECNOLOGÍAS DE TELECOMUNICACIÓN/4 AÑO/2º CUATRIMESTRE/TFG/SCRIPTS/VCTK grabaciones/Sin caja/BOOM 3/test';
carpeta_VCTK_grabados = '/Users/javito/Library/CloudStorage/OneDrive-UNIVERSIDADDEGRANADA/GRADO EN INGENIERÍA DE TECNOLOGÍAS DE TELECOMUNICACIÓN/4 AÑO/2º CUATRIMESTRE/TFG/SCRIPTS/VCTK grabaciones/Sin caja/VM-BS35/test';
%carpeta_VCTK_grabados = '/Users/javito/Library/CloudStorage/OneDrive-UNIVERSIDADDEGRANADA/GRADO EN INGENIERÍA DE TECNOLOGÍAS DE TELECOMUNICACIÓN/4 AÑO/2º CUATRIMESTRE/TFG/SCRIPTS/VCTK grabaciones/Sin caja/iPhone/test';
%carpeta_VCTK_grabados = '/Users/javito/Library/CloudStorage/OneDrive-UNIVERSIDADDEGRANADA/GRADO EN INGENIERÍA DE TECNOLOGÍAS DE TELECOMUNICACIÓN/4 AÑO/2º CUATRIMESTRE/TFG/SCRIPTS/VCTK grabaciones/Sin caja/iPad/test';

%archivo_respuesta_ss = 'BOOM 3 30 M80.wav';
archivo_respuesta_ss = 'VM-BS35 35 M80.wav';
%archivo_respuesta_ss = 'iPhone 100 M80.wav';
%archivo_respuesta_ss = 'iPad 100 M80.wav';

% Importamos la grabación
[y, ~] = audioread(fullfile(carpeta_respuestas_SS, archivo_respuesta_ss));

% Representamos el SS grabado
duracion_SS = length(y)/fs;
t_SS = (0:1/fs:duracion_SS-1/fs);

% Tiempo
figure;
plot(t_SS, y);
title('SS grabado');
xlabel('Tiempo (s)');
grid on;

% Frecuencia (una señal y su FFT tienen la misma cantidad de muestras)
Y = fft(y);
len_y = length(y);
f = (0:len_y-1) * (fs/len_y)/1000; % Hz

figure;
plot(f(1:length(y)/2), abs(Y(1:length(y)/2)))
title('SS en frecuencia')
xlabel('Frecuencia (kHz)')
ylabel('Amplitud')
xlim([0 (fs/2)/1000])
grid on

%% Sincronización temporal cruzada
[cor, lag] = xcorr(y, x);         % Busca dónde se parecen más
[~, idx] = max(abs(cor));         % Encuentra el pico de coincidencia
retraso = lag(idx);               % Muestras de retraso

% Recortar el silencio inicial para alinearla con x
if retraso > 0
    y = y(retraso+1 : end);
end

% Rellenar con ceros o recortar para que midan EXACTAMENTE lo mismo
if length(y) > length(x)
    y = y(1:length(x));
else
    y = [y; zeros(length(x)-length(y), 1)]; 
end

%% Nonlinear (de)convolution
% Nonlinear convolution in frequency domain:
Y = fft(y)./fs;   % FFT of the output signal
len = length(y);
% frequency axis
f_ax = linspace(0,fs,len+1).'; f_ax(end) = [];

% analytical expression of the spectra of the synchronized swept-sine
% [Novak et al. (2015)] "Synchronized swept-sine: Theory, application,
% and implementation. JAES 63(10), pp.786-798., Eq. (42)
X = 1/2*sqrt(L./f_ax).*exp(1i*2*pi*f_ax*L.*(1 - log(f_ax/f1)) - 1i*pi/4); 

% Deconvolution
H = Y./X; H(1) = 0;      % avoid Inf at DC

h = ifft(H,'symmetric'); % impulse response

% -- end of the nonlinear (de)convolution
%% -- plot the Impulse Response
figure;
plot((-length(h):length(h)-1)./fs,[h; h]);
xlim([-3 1]);
ylim([-2 2]*1e-3)
xlabel('Tiempo (s)');
title('Impulse Response');
grid on;

% -- end of plot the Impulse Response

%% -- separation of higher harmonic impulse responses
% positions of higher harmonic IRs
N = 6; % number of harmonics to study
dt = L.*log(1:N).*fs; % Separación en número de muestras entre las respuestas al impulso

% rounded positions [samples]
dt_ = round(dt);
% non-integer difference
dt_rem = dt - dt_;

% circular periodisation of IR
len_IR = 2^13;
pre_IR = len_IR / 2;
h_pos = [h; h(1:len_IR)];

% frequency axis definition
axe_w = linspace(0,2*pi,len_IR+1).'; axe_w(end) = [];

% space localisation for IRs
hm = zeros(len_IR,N);

st0 = length(h_pos);
for n = 1:N
    % start position of n-th IR
    st = length(h) - dt_(n) - pre_IR;
    % end position of n-th IR
    ed = min(st + len_IR, st0);
    
    % separation of IRs
    hm(1:ed-st,n) = h_pos(st+1:ed);
    
    % Non-integer sample delay correction
    Hx = fft(hm(:,n)) .* exp(-1i*dt_rem(n)*axe_w);
    hm(:,n) = ifft(Hx,'symmetric');
    
    % last sample poition for the next IR
    st0 = st - 1;
end

% -- end of the separation of higher harmonic impulse responses
%% Higher Harmonic Frequency Responses (HHFRs)
Hm = fft(hm);

% -- end of Higher Harmonic Frequency Responses (HHFRs)
%% -- plot the HHFRs
figure_line_colors = [
    1.00  0.00  0.00;  % H_1(f): Rojo puro 
    1.00  0.65  0.20;  % H_2(f): Naranja clarito / Melocotón
    0.65  0.35  0.90;  % H_3(f): Morado suave
    0.35  0.75  0.95;  % H_4(f): Azul clarito / Celeste
    0.95  0.45  0.65;  % H_5(f): Rosa pastel
    0.20  0.85  0.60   % H_6(f): Verde menta clarito
];
set(groot,'defaultAxesColorOrder',figure_line_colors);

figure;
plot(axe_w*fs/2/pi/1000,20*log10(abs(Hm)));
xlim([0, (fs/2)/1000]);
title('HHFRs');
xlabel('Frecuencia (kHz)');
ylabel('Amplitud (dB)');
legend({'H_1(f)','H_2(f)','H_3(f)', 'H_4(f)', 'H_5(f)', 'H_6(f)'});
grid on; box on;

% -- end of plot the HHFRs

%% Estimation of filters Gm of Generalized Hammerstein model (Diagonal Volterra Kernels)
% Coefficients A of the transform between the Hm and Gm
A(N,N) = 0;
for n = 1:N
    for m = 1:N
        if ( (n>=m) && (mod(n+m,2)==0) )
            % Eq. (48) of [Novak et al. (2010)] 
            A(n,m) = (((-1)^(2*n+(1-m)/2))/(2^(n-1)))*nchoosek(n,(n-m)/2) ;
        end
    end
end

% tranform the HHFR Hm to filters Gm
Gm = Hm/A;

% -- end of the Estimation of filters Gm of Generalized Hammerstein model

%% -- plot the filters G_m of the Generalized Hammerstein model
% calculate the theoretical FRF of the filters to compare them
% G_theo = zeros(size(Hm));
% for n=1:N
%     G_theo(:,n) = freqz(b_coeff(n,:), a_coeff(n,:), size(Gm,1), 'whole');
% 
% end

% and compare with the estimated filters Gm with the theoretical ones
% f_ax = linspace(0,fs,length(Gm)+1);
% f_ax(end) = [];
% 
% for n=1:N
%     figure;
%     % Amplitud
%     axes;
%     plot(f_ax/1000,20*log10(abs(Gm(:,n))),'Color',figure_line_colors(n,:));
%     % plot(f_ax/1000,abs(Gm(:,n)),'Color',figure_line_colors(n,:))
%     hold on;
%     title(['Filtro G_' num2str(n) '(f)']);
%     xlabel('Frecuencia (kHz)');
%     ylabel('Amplitud (dB)');
%     xlim([0, (fs/2)/1000]);
%     grid on; box on;
%     set(gca,'OuterPosition',[0 0 1/2 1])
% 
%     % Fase
%     axes;
%     semilogx(f_ax/1000, angle(Gm(:,n).*exp(-1i*axe_w*pre_IR)),'Color',figure_line_colors(n,:));
%     hold on;
%     title(['Filtro G_' num2str(n) '(f)']);
%     xlabel('Frecuencia (kHz)');
%     ylabel('Fase (rad)');
%     xlim([0, (fs/2)/1000]);
%     ylim([-pi, pi]);
%     grid on; box on;
%     set(gca,'OuterPosition',[1/2 0 1/2 1])
% 
% end

% -- end of plot the filters G_m of the Generalized Hammerstein model

%% Filtrado con Modelo de Hammerstein

% Pasar los filtros Gm (frecuencia) al dominio del tiempo
% 'symmetric' asegura que el resultado sea puramente real, eliminando errores numéricos
gm_tiempo = ifft(Gm, 'symmetric');

% Cargar tu señal de voz limpia
archivo_limpio = 'p334_021.wav';
[x_limpia, ~] = audioread(fullfile(carpeta_VCTK_limpios, archivo_limpio));

% Ajuste de tamaños
len_x = length(x_limpia);
len_g = size(Gm, 1); % Tamaño de los filtros
len_fft = len_x + len_g - 1; % Tamaño matemático exacto de la salida

% Tamaños adecuados (producto de señal limpia X(f) con filtros G_m(f))
Gm_full = fft(gm_tiempo, len_fft);

% Aplicar el modelo rama por rama
N_filtros = size(Gm, 2); % Número de filtros
y_sim_full = zeros(len_fft, 1);

for m = 1:N_filtros
    % Cada grado de respuesta al impulso está elevado a la potencia m
    x_pow = x_limpia .^ m;

    % Pasar la rama al dominio de la frecuencia
    X_pow = fft(x_pow, len_fft);

    % PRODUCTO EN FRECUENCIA
    Y_rama = X_pow .* Gm_full(:, m);
    
    % Vuelta al dominio del tiempo y suma a la señal total
    y_rama_tiempo = ifft(Y_rama, 'symmetric');
    y_sim_full = y_sim_full + y_rama_tiempo;
    
end

% Normalización de pico y submuestreo
y_sim_full = resample(y_sim_full, 1, 3);
y_sim_full = y_sim_full / max(abs(y_sim_full));

% Guardar el audio simulado con el GPHM
% audiowrite('VM-BS35 Hammerstein p334_021.wav', y_sim_full, fs/3);

%% Dibujar Señal limpia, Hammerstein y Grabada

% Grabación del altavoz
archivo_grabado = 'VM-BS35 p334_021.wav';
[y_grabado, ~] = audioread(fullfile(carpeta_VCTK_grabados, archivo_grabado));

% Normalización de la señal limpia y grabada para su representación
x_limpia = x_limpia(1:3:end);
x_limpia = x_limpia / max(abs(x_limpia));

y_grabado = resample(y_grabado, 1, 3);
y_grabado = y_grabado / max(abs(y_grabado));

% Ver en tiempo ambos audios
t1 = (0:length(x_limpia)-1) / (fs/3);
t2 = (0:length(y_sim_full)-1) / (fs/3);
t3 = (0:length(y_grabado)-1) / (fs/3);

figure;

subplot(3,1,1);
plot(t1, x_limpia);
title('Señal limpia');
xlabel('Tiempo (s)');
ylabel('Amplitud');
grid on;

subplot(3,1,2);
plot(t2, y_sim_full);
title('Hammerstein');
xlabel('Tiempo (s)');
ylabel('Amplitud');
grid on;

subplot(3,1,3);
plot(t3, y_grabado);
title('Grabación');
xlabel('Tiempo (s)');
ylabel('Amplitud');
grid on;

% Guardamos los filtros Gm_full como .mat para poder hacer DA masivo
nombre_salida = 'Hammerstein VM-BS35.mat';
save(nombre_salida, 'gm_tiempo', 'Gm', 'N', 'fs');
fprintf('Modelo de Hammerstein guardado en: %s  (N=%d armonicos)\n', nombre_salida, N);