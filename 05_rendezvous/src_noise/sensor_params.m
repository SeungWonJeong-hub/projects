function P = sensor_params(grade)
% sensor_params
% 가속도계 등급별 사양을 구조체로 반환한다.
%
% 입력:
% grade : 'QA3000'  - Honeywell QA3000-030 (석영 진자 서보 가속도계, 1축 단품, 항법급 최상위)
%         'LN200S'  - Northrop Grumman LN-200S (IMU, 자이로 광섬유 + 실리콘 MEMS 가속도계)
%         'STIM300' - Safran Sensonor STIM300 (소형 MEMS IMU)   ← rendezvous_1117 에서 추가
%
% 출력:
% P : 시뮬레이션용 파라미터 구조체 (SI 단위, m/s^2 기준)
%
% [수치 출처]
%  LN-200S : Northrop Grumman "LN-200S & LN-200HPS IMU" Datasheet
%            DS-474-JYC-0213 (2013)
%  QA-3000 : Honeywell "Q-Flex QA-3000 Accelerometer" Brochure
%            N61-2546-000-000 (2020)
%  STIM300 : Sensonor "STIM300 Product Brief" Ed. 2017-08 (아래 3절)
%
% [주의 - 가정 A-1]
%  LN-200S·QA3000 데이터시트에는 '바이어스 불안정성(bias instability)' 항목이 없다.
%  따라서 두 등급의 P.B 와 세 등급 모두의 P.T_B 는 동급 센서의 통상 범위를 참고한 가정치이며,
%  측정 근거가 없다. 실제 센서의 Allan 편차 곡선으로 확정해야 한다.
%  STIM300 은 데이터시트 bias instability(0.05 mg)를 P.B 로 쓴다. 다만 Allan 편차의 bias instability 와
%  1차 Gauss-Markov 정상상태 표준편차는 O(1) 배수만큼 다른 양이므로 이것도 근사(★)다.

%% =========================
% 0. 공통 상수
%% =========================
g = 9.80665;          % 표준중력가속도 [m/s^2]

switch upper(grade)

    %% =========================
    % 1. LN-200S (기준 센서)
    %% =========================
    case 'LN200S'
        P.name  = 'LN-200S';
        P.sb0   = 300e-6 * g;      % 바이어스 반복도 300 ug (1sigma)
        P.VRW   =  35e-6 * g;      % 잡음밀도 35 ug/sqrt(Hz)
        P.k_sf  = 300e-6;          % 스케일팩터 오차 300 ppm (1sigma)
        P.theta =   0.1e-3;        % 축 정렬 오차 0.1 mrad (1sigma)
        P.a_max =    40 * g;       % 측정 레인지 +-40 g
        P.res   =     0;           % 분해능 미공개 -> 양자화 없음
        P.tau   =    20;           % EMA 시정수 [s] (demo2 실측 최적값)

    %% =========================
    % 2. QA3000-030 (상위 옵션)
    %% =========================
    case 'QA3000'
        P.name  = 'QA3000-030';
        P.sb0   =  40e-6 * g;      % 1년 복합 반복도 40 ug
        % 고유잡음 < 7 ug-rms (0-10 Hz) -> 잡음밀도로 환산: 7/sqrt(10)
        P.VRW   = (7/sqrt(10)) * 1e-6 * g;
        P.k_sf  =  80e-6;          % 스케일팩터 반복도 80 ppm
        P.theta =  70e-6;          % 축 정렬 반복도 70 urad
        P.a_max =    60 * g;       % 측정 레인지 +-60 g
        P.res   =   1e-6 * g;      % 분해능/문턱값 < 1 ug
        P.tau   =     1;           % EMA 시정수 [s] (demo2 실측 최적값)

    %% =========================
    % 3. STIM300 (저가 MEMS IMU, 소형 위성 표준)   ← 2026-11-17 rendezvous_1117 에서 추가
    %% =========================
    % 출처: Sensonor "STIM300 Product Brief" Ed. 2017-08, ACCELEROMETER 표 (±10 g 판)
    %   Input range ±10 g, Resolution 1.9 µg, Bias instability 0.05 mg,
    %   Velocity random walk 0.07 m/s/√h, Bias error over temperature gradients ±2 mg rms (ΔT ≤ 1 °C/min),
    %   Scale factor accuracy ±300 ppm, Misalignment 1 mrad
    % 데이터시트에 turn-on 바이어스 반복도 항목이 없다 → sb0 는 "온도 변화 바이어스 오차 2 mg rms" 를
    %   대신 쓴 가정값(★). 고정 영점은 coast 평균으로 빠지므로 결과에 거의 영향이 없다.
    % 바이어스 불안정성은 데이터시트 값(0.05 mg)을 B 로 쓴다. 상관시간 T_B 는 없음 → 100 s 가정(★, 다른 등급과 같게).
    case 'STIM300'
        P.name  = 'STIM300';
        P.sb0   = 2e-3 * g;        % 영점 오차 2 mg (★ 온도 바이어스 오차로 대신)
        P.VRW   = 0.07/60;             % 0.07 m/s/√h = 0.07/60 m/s²/√Hz (= 119 µg/√Hz)
        P.k_sf  = 300e-6;          % 스케일팩터 정확도 300 ppm
        P.theta = 1e-3;            % 축 정렬 오차 1 mrad (시뮬레이션에서 안 씀)
        P.a_max = 10 * g;          % 측정 레인지 ±10 g
        P.res   = 1.9e-6 * g;      % 분해능 1.9 µg
        P.tau   = 20;              % EMA 시정수 [s] (2026-11-17 스윕: 코스트 492 s 뒤 영점 추정 오차 RMS τ 10/20/40 s = 29.9/26.3/28.4 µg → 20 s)

    otherwise
        error('sensor_params:unknownGrade', ...
              '알 수 없는 등급입니다: %s  (LN200S, QA3000, STIM300)', grade);
end

%% =========================
% 4. 운용 설정 (공통)
%% =========================
P.g       = g;
P.dt      = 0.01;                  % 참고용 (미사용) : 연소 중 샘플 주기 [s]. 실제 샘플 주기는 호출 때 h 로 준다
P.sigma_n = P.VRW / sqrt(P.dt);    % 참고용 (미사용) : 100 Hz 샘플 잡음 표준편차. 실제로는 noise_gen 이 VRW/√h 로 계산

%% =========================
% 5. 바이어스 표류 모델 (가정 A-1)
%% =========================
% 1차 Gauss-Markov 과정으로 모델링한다.
%   b(k+1) = exp(-dt/T_B) b(k) + w,   std(b) -> B  (정상상태)
P.B   = 15e-6 * g;                 % 바이어스 불안정성 15 ug   <- 가정
P.T_B = 100;                       % 상관시간 100 s            <- 가정
if strcmpi(grade, 'STIM300')
    P.B = 0.05e-3 * g;             % STIM300 은 데이터시트 값 0.05 mg (T_B 는 그대로 가정)
end

%% =========================
% 6. 바이어스 추정기 설정
%% =========================
% P.tau 는 등급별로 위에서 설정한다(Allan 최소점이 센서마다 다르기 때문).
%   LN-200S   : 잡음이 커서 오래 평균해야 한다   -> tau ~ 20 s  (demo2_bias_estimation 스윕)
%   QA3000-030: 잡음이 작아 짧게 평균해도 된다   -> tau ~  1 s  (demo2_bias_estimation 스윕)
%   STIM300   : 잡음이 크다                       -> tau ~ 20 s  (2026-11-17 스윕, 위 3절)
% 이론 최적값 τ ≈ VRW·√(T_B/2)/B 로도 16.5 / 1.0 / 16.8 s 로 비슷하다.
P.gate_k = 5;                      % 참고용 (미사용) : 실제 문턱은 noise_params 의 np.accel.gate_k

end
